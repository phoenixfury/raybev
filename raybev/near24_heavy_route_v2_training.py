"""Proposal ranking, size and region targets for the second heavy route."""

import math
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .detection import in_bev_range
from .near24_heavy_region_training import _jitter_vehicle_boxes
from .near24_heavy_route import heavy_region_log_scores
from .near24_metrics import MATCH_METERS
from .near24_training import TRUCK_BUS, heavy_proposal_loss


class RegionSupervision(NamedTuple):
    gate_group: torch.Tensor
    center_error: torch.Tensor
    associated: torch.Tensor
    decoded: torch.Tensor
    preferred: torch.Tensor
    rivals: torch.Tensor


def _balanced_mean(errors, groups, group_count, distributed_batch, weights=None):
    counts = torch.bincount(groups, minlength=group_count)
    sums = errors.new_zeros(group_count).scatter_add_(0, groups, errors)
    world = 1
    if distributed_batch:
        dist.all_reduce(counts)
        world = dist.get_world_size()
    present = (counts > 0).to(sums)
    if weights is not None:
        present = present * sums.new_tensor(weights)
    return world * (sums / counts.clamp_min(1) * present).sum() / present.sum().clamp_min(1.)


def heavy_route_v2_dense_loss(dense, outputs, targets, neighbors, cfg, *, distributed_batch=False):
    """Train the actual heavy peak score and its dedicated log-LWH residual."""
    proposal, subtype = heavy_proposal_loss(dense[:, :3], targets, distributed_batch=distributed_batch)
    primary, adjacent, owner, slot, desired_xy = neighbors
    b, r, c = primary
    nb, nr, nc = adjacent
    regression, classes = targets[1], targets[3]
    offsets, base_size = outputs[1], outputs[3]
    truck, bus = TRUCK_BUS
    category = classes[b, 0, r, c]
    heavy = (category == truck) | (category == bus)
    heavy_neighbor = heavy[owner]
    primary_score = dense[b, 0, r, c].float()
    adjacent_score = dense[nb, 0, nr, nc].float()
    with torch.no_grad():
        primary_error = (offsets[b, :, r, c].float() - regression[b, :2, r, c]).norm(dim=1)
        adjacent_error = (offsets[nb, :, nr, nc].float() - desired_xy).norm(dim=1)
        # A small temperature rewards sub-cell improvements within the 0.5 m match radius.
        center_value = -primary_error * cfg.bev_resolution / .05
        neighbor_value = -adjacent_error * cfg.bev_resolution / .05

    scores = primary_score.new_full((len(b), 5), -1.e4)
    values = torch.full_like(scores, -1.e4)
    scores[:, 0], values[:, 0] = primary_score, center_value
    scores[owner, slot + 1], values[owner, slot + 1] = adjacent_score, neighbor_value
    ranked = heavy & (torch.bincount(owner, minlength=len(b)) > 0)
    rank_errors = F.kl_div(scores[ranked].log_softmax(1), values[ranked].softmax(1),
                           reduction='none').sum(1)
    rank = _balanced_mean(rank_errors, (category[ranked] == bus).long(), 2, distributed_batch)

    true_log_size = regression[b, 3:6, r, c]
    primary_size = base_size[b, :, r, c].detach().float() + dense[b, 3:, r, c].float()
    adjacent_size = base_size[nb, :, nr, nc].detach().float() + dense[nb, 3:, nr, nc].float()
    primary_size_error = F.smooth_l1_loss(primary_size[heavy], true_log_size[heavy],
                                         reduction='none', beta=.1).mean(1)
    size_owner = owner[heavy_neighbor]
    neighbor_size_error = F.smooth_l1_loss(adjacent_size[heavy_neighbor], true_log_size[size_owner],
                                          reduction='none', beta=.1).mean(1)
    neighbor_sum = neighbor_size_error.new_zeros(len(b)).scatter_add_(0, size_owner, neighbor_size_error)
    neighbor_count = torch.bincount(size_owner, minlength=len(b))
    per_box_size_error = (primary_size_error + neighbor_sum[heavy]) / (1 + neighbor_count[heavy])
    size = _balanced_mean(per_box_size_error, (category[heavy] == bus).long(), 2, distributed_batch)
    return proposal, subtype, rank, size


def _footprint_separation(boxes, truth, delta):
    """Measure the largest separating-axis gap between two oriented footprints."""
    truth_cos, truth_sin = truth[:, 6].cos(), truth[:, 6].sin()
    box_cos, box_sin = boxes[:, 6, None].cos(), boxes[:, 6, None].sin()
    dx, dy = delta.unbind(-1)
    box_long, box_wide = boxes[:, 3:5, None].unbind(1)
    truth_long, truth_wide = truth[:, 3:5].unbind(1)
    box_long, box_wide = box_long * .5, box_wide * .5
    truth_long, truth_wide = truth_long * .5, truth_wide * .5
    cos = (box_cos * truth_cos + box_sin * truth_sin).abs()
    sin = (box_sin * truth_cos - box_cos * truth_sin).abs()
    gaps = torch.stack((
        (dx * truth_cos + dy * truth_sin).abs() - (truth_long + box_long * cos + box_wide * sin),
        (dy * truth_cos - dx * truth_sin).abs() - (truth_wide + box_long * sin + box_wide * cos),
        (dx * box_cos + dy * box_sin).abs() - (box_long + truth_long * cos + truth_wide * sin),
        (dy * box_cos - dx * box_sin).abs() - (box_wide + truth_long * sin + truth_wide * cos)))
    return gaps.amax(dim=0)


def _decoded_supervision(boxes, truth, truth_groups):
    """Associate clear centers and unique footprint rivals, protecting ignored boxes."""
    group = torch.full_like(boxes[:, 0], -1, dtype=torch.long)
    owner = torch.full_like(group, -1)
    if not len(truth):
        return group.fill_(3), owner, boxes.new_zeros(len(boxes))

    delta = boxes[:, None, :2] - truth[None, :, :2]
    distances = delta.norm(dim=-1)
    distance, nearest = distances.min(dim=1)
    separation = _footprint_separation(boxes, truth, delta)
    overlaps = separation <= 0.
    guarded = separation <= .25
    known = truth_groups >= 0
    unambiguous = ~(guarded & ~known).any(dim=1)
    nearby = ((distance <= .75) & ((distances <= .75).sum(dim=1) == 1) & known[nearest]
              & unambiguous)
    background = (distance > 1.) & ~guarded.any(dim=1)
    group[nearby] = truth_groups[nearest[nearby]]
    group[background] = 3

    dominant = overlaps.long().argmax(dim=1)
    heavy = known & (truth_groups < 2)
    rival = (overlaps.sum(dim=1) == 1) & heavy[dominant] & unambiguous & ~nearby
    # The visible body is positive for identity even when its center is wrong.
    # The match score below is responsible for rejecting the displaced box.
    owner[rival] = dominant[rival]
    group[rival] = truth_groups[dominant[rival]]
    centered_heavy = nearby & heavy[nearest]
    owner[centered_heavy] = nearest[centered_heavy]
    error = distances.gather(1, owner.clamp_min(0)[:, None])[:, 0]
    return group, owner, error


def _jitter_near_misses(boxes):
    shifted = _jitter_vehicle_boxes(boxes)
    angle, length = torch.rand_like(boxes[:, :2]).T
    angle = angle * (2 * math.pi)
    length = MATCH_METERS + .05 + length * .8
    shifted[:, :2] = boxes[:, :2] + torch.stack((angle.cos(), angle.sin()), 1) * length[:, None]
    return shifted


def _rank_pairs(associations, errors, decoded, gate, truth_count):
    """Prefer the best usable decoded box, falling back to an exact positive."""
    owners = torch.arange(truth_count, device=errors.device)
    belongs = associations[:, None] == owners
    confirmed = (errors <= MATCH_METERS) & (gate >= 0) & (gate < 2)
    eligible = belongs & confirmed[:, None]
    # Exact boxes are available to teach rank when recall from top K is zero.
    # A usable decoded peak gives the ranker an inference-time positive instead.
    order_cost = (errors + (~decoded).float())[:, None].masked_fill(~eligible, float('inf'))
    best = order_cost.argmin(dim=0)
    rival = belongs & (errors[:, None] >= errors[best][None] + .05) & eligible.any(dim=0)
    row, col = rival.nonzero(as_tuple=True)
    return best[col], row


@torch.no_grad()
def heavy_route_v2_training_samples(candidates, batch_boxes, cfg):
    """Build gate/subtype examples and same-object ranking pairs for each frame."""
    if len(candidates) != len(batch_boxes):
        raise ValueError('One heavy candidate tensor is required for each training frame')
    region_boxes, supervision = [], []
    truck, bus = TRUCK_BUS
    for proposals, gt in zip(candidates, batch_boxes):
        proposals = proposals[:, :7].float()
        proposals = proposals[proposals.isfinite().all(1) & (proposals[:, 3:6] > 0).all(1)
                              & in_bev_range(proposals, cfg)]
        truth = gt.to(proposals)
        truth = truth[truth.isfinite().all(1) & (truth[:, 3:6] > 0).all(1)]
        valid = in_bev_range(truth, cfg) & (truth[:, 7] >= 0) & (truth[:, 7] < cfg.num_classes)
        groups = torch.full_like(truth[:, 7], -1, dtype=torch.long)
        groups[valid] = 2
        groups[valid & (truth[:, 7] == truck)] = 0
        groups[valid & (truth[:, 7] == bus)] = 1

        heavy_indices = ((groups >= 0) & (groups < 2)).nonzero(as_tuple=True)[0]
        light_indices = (groups == 2).nonzero(as_tuple=True)[0]
        light_indices = light_indices[torch.randperm(len(light_indices), device=light_indices.device)[:8]]
        exact = truth[heavy_indices, :7]
        shifted = torch.cat((_jitter_vehicle_boxes(exact), _jitter_near_misses(exact)))
        shifted_group, shifted_owner, shifted_error = _decoded_supervision(shifted, truth, groups)
        shifted_keep = in_bev_range(shifted, cfg) & (shifted_owner == heavy_indices.repeat(2))
        decoded_group, decoded_owner, decoded_error = _decoded_supervision(proposals, truth, groups)
        decoded_keep = (decoded_group >= 0) | (decoded_owner >= 0)
        decoded_boxes = proposals[decoded_keep]

        boxes = torch.cat((exact, truth[light_indices, :7], shifted[shifted_keep], decoded_boxes))
        gate = torch.cat((groups[heavy_indices], groups[light_indices], shifted_group[shifted_keep],
                          decoded_group[decoded_keep]))
        owners = torch.cat((heavy_indices, torch.full_like(light_indices, -1), shifted_owner[shifted_keep],
                            decoded_owner[decoded_keep]))
        error = torch.cat((boxes.new_zeros(len(heavy_indices) + len(light_indices)), shifted_error[shifted_keep],
                           decoded_error[decoded_keep]))
        decoded = torch.arange(len(boxes), device=boxes.device) >= len(boxes) - len(decoded_boxes)
        if len(heavy_indices):
            preferred, rivals = _rank_pairs(owners, error, decoded, gate, len(truth))
        else:
            preferred = rivals = owners[:0]
        region_boxes.append(boxes)
        supervision.append(RegionSupervision(gate, error, owners >= 0, decoded, preferred, rivals))
    return region_boxes, supervision


def heavy_route_v2_region_loss(region_predictions, supervision, *, distributed_batch=False):
    """Train separate rejection, subtype and center-match probability estimates."""
    if len(region_predictions) != len(supervision):
        raise ValueError('One supervision record is required for each region prediction tensor')
    logits = torch.cat(region_predictions).float()
    groups = torch.cat([item.gate_group for item in supervision])
    gate = groups >= 0
    gate_errors = F.binary_cross_entropy_with_logits(logits[gate, 0], (groups[gate] < 2).float(),
                                                     reduction='none')
    gate_loss = _balanced_mean(gate_errors, groups[gate], 4, distributed_batch)
    subtype = gate & (groups < 2)
    subtype_errors = F.cross_entropy(logits[subtype, 1:3], groups[subtype], reduction='none')
    subtype_loss = _balanced_mean(subtype_errors, groups[subtype], 2, distributed_batch)

    associated = torch.cat([item.associated for item in supervision])
    decoded = torch.cat([item.decoded for item in supervision])
    error = torch.cat([item.center_error for item in supervision])
    # Quality estimates a match conditional on a heavy association. The gate
    # learns background rejection and decoded boxes dominate quality training.
    matched = (error[associated] <= MATCH_METERS).float()
    quality_errors = F.binary_cross_entropy_with_logits(logits[associated, 3], matched, reduction='none')
    quality_loss = _balanced_mean(quality_errors, (~decoded[associated]).long(), 2,
                                  distributed_batch, weights=(1., .25))

    log_score = heavy_region_log_scores(logits)
    # Supervise the same class-specific score used by decoding and NMS.
    # Wrong subtypes, displaced boxes and known non-heavy boxes are negatives.
    joint = logits.shape[1] == 6
    # Matched synthetic crops supplement the scarce decoded positives,
    # while all explicit negatives come from the decoder.
    supported = gate & (decoded | (joint & associated & (error <= MATCH_METERS)))
    classes = torch.arange(2, device=logits.device)
    correct = (groups[supported, None] == classes) & (error[supported, None] <= MATCH_METERS)
    matched_log_score = log_score[supported]
    score_errors = torch.where(correct, -matched_log_score,
                               -torch.log(-torch.expm1(matched_log_score.clamp(max=-1.e-6))))
    score_groups = torch.where(correct, classes, 2)
    if joint:
        # Keep direct logits numerically stable when learning high confidence.
        score_errors = F.binary_cross_entropy_with_logits(logits[supported, 4:6], correct.float(),
                                                           reduction='none')
    score_loss = _balanced_mean(score_errors.flatten(), score_groups.flatten(), 3, distributed_batch)

    per_frame_score = log_score.split([len(frame) for frame in region_predictions])
    rank_errors, rank_groups = [], []
    for scores, item in zip(per_frame_score, supervision):
        best, rivals = item.preferred, item.rivals
        subtype = item.gate_group[best]
        margin = (item.center_error[rivals] - item.center_error[best]).clamp(.05, 1.)
        rank_errors.append(F.relu(scores[rivals, subtype] - scores[best, subtype] + margin))
        rank_groups.append(subtype)
    rank_loss = _balanced_mean(torch.cat(rank_errors), torch.cat(rank_groups), 2, distributed_batch)
    return gate_loss, subtype_loss, rank_loss, quality_loss, score_loss


@torch.no_grad()
def center_refinement_samples(candidates, batch_boxes, cfg):
    """Use decoded and synthetic displaced boxes with an unambiguous heavy owner."""
    from .near24_heavy_route import HEAVY_CENTER_CORRECTION_M

    samples, targets = [], []
    truck, bus = TRUCK_BUS
    for decoded, gt in zip(candidates, batch_boxes):
        truth = gt.to(decoded)
        truth = truth[truth.isfinite().all(1) & (truth[:, 3:6] > 0).all(1)]
        if not len(truth):
            samples.append(decoded[:0, :7])
            targets.append(decoded[:0, :2])
            continue
        valid = in_bev_range(truth, cfg) & (truth[:, 7] >= 0) & (truth[:, 7] < cfg.num_classes)
        heavy = valid & ((truth[:, 7] == truck) | (truth[:, 7] == bus))
        groups = torch.where(valid, 2, -1).long()
        groups[heavy & (truth[:, 7] == truck)] = 0
        groups[heavy & (truth[:, 7] == bus)] = 1
        exact = truth[heavy, :7]
        shifted = _jitter_vehicle_boxes(exact)
        # Include longitudinal errors on elongated boxes, observed in suppression traces.
        local = (torch.rand_like(exact[:, :2]) * 2. - 1.) * exact.new_tensor((1.8, .65))
        yaw = exact[:, 6]
        shifted[:, 0] = exact[:, 0] + local[:, 0]*yaw.cos() - local[:, 1]*yaw.sin()
        shifted[:, 1] = exact[:, 1] + local[:, 0]*yaw.sin() + local[:, 1]*yaw.cos()
        boxes = torch.cat((decoded[:, :7], exact, shifted))
        _, owner, error = _decoded_supervision(boxes, truth, groups)
        keep = (owner >= 0) & (error <= HEAVY_CENTER_CORRECTION_M) & in_bev_range(boxes, cfg)
        samples.append(boxes[keep])
        targets.append(truth[owner[keep], :2] - boxes[keep, :2])
    return samples, targets


def center_refinement_loss(shifts, targets, *, distributed_batch=False):
    errors = F.smooth_l1_loss(torch.cat(shifts).float(), torch.cat(targets).float(),
                              beta=.15, reduction='none').sum(1)
    return _balanced_mean(errors, torch.zeros_like(errors, dtype=torch.long), 1, distributed_batch)
