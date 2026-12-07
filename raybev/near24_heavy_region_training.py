"""Training examples and class balancing for the heavy box-region classifier."""

import math

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .detection import in_bev_range
from .near24_heavy_route import REGION_CLASSES


def _jitter_vehicle_boxes(boxes):
    """Train with realistic errors in decoded positions, sizes and orientations."""
    noise = torch.rand_like(boxes) * 2. - 1.
    translation = noise[:, :3] * boxes.new_tensor((.35, .35, .1))
    dimensions = boxes[:, 3:6] * (noise[:, 3:6] * .15).exp()
    heading = boxes[:, 6:] + noise[:, 6:] * math.radians(12)
    return torch.cat((boxes[:, :3] + translation, dimensions, heading), dim=1)


def _decoded_example_labels(proposals, truth, label_ids):
    background_label = len(REGION_CLASSES) - 1
    labels = torch.full_like(proposals[:, 0], -1, dtype=torch.long)
    if not len(truth):
        return labels.fill_(background_label)
    delta = proposals[:, None, :2] - truth[None, :, :2]
    distance, nearest = delta.square().sum(-1).min(dim=1)
    nearby = (distance <= .75 ** 2) & (label_ids[nearest] >= 0)

    # Only use negatives with clear space around the candidate. Project the
    # candidate's extent onto each annotation's axes so the long body of a
    # truck or an ignored box can protect a region far from its center.
    cos_yaw, sin_yaw = truth[:, 6].cos(), truth[:, 6].sin()
    along = delta[..., 0] * cos_yaw + delta[..., 1] * sin_yaw
    across = -delta[..., 0] * sin_yaw + delta[..., 1] * cos_yaw
    angle = proposals[:, None, 6] - truth[None, :, 6]
    cos_delta, sin_delta = angle.cos().abs(), angle.sin().abs()
    half_length, half_width = (proposals[:, dim, None] / 2. for dim in (3, 4))
    along_extent = cos_delta * half_length + sin_delta * half_width
    across_extent = sin_delta * half_length + cos_delta * half_width
    overlap = ((along.abs() <= along_extent + truth[None, :, 3] / 2. + .5) &
               (across.abs() <= across_extent + truth[None, :, 4] / 2. + .5))
    background = (distance > 1.) & ~overlap.any(dim=1)
    labels[background] = background_label
    labels[nearby] = label_ids[nearest[nearby]]
    return labels


@torch.no_grad()
def heavy_region_training_samples(proposals, batch_boxes, cfg):
    """Mix labelled/jittered vehicles with boxes decoded by the current model."""
    if len(proposals) != len(batch_boxes):
        raise ValueError('Region proposals and training boxes must have the same batch size')
    sampled_boxes, sampled_labels = [], []
    for candidates, gt in zip(proposals, batch_boxes):
        candidates = candidates[:, :7].float()
        candidates = candidates[candidates.isfinite().all(1) &
                                (candidates[:, 3:6] > 0).all(1) & in_bev_range(candidates, cfg)]
        gt = gt.to(candidates, non_blocking=True)
        gt = gt[gt.isfinite().all(1) & (gt[:, 3:6] > 0).all(1)]
        label_ids = torch.full_like(gt[:, 7], -1, dtype=torch.long)
        valid = in_bev_range(gt, cfg)
        supervised = []
        for label, cls in enumerate(REGION_CLASSES[:-1]):
            belongs = (gt[:, 7] == cls) & valid
            label_ids[belongs] = label
            indices = belongs.nonzero(as_tuple=False)[:, 0]
            if label >= 2:
                # Decode adds hard negatives from the proposal path. Cap the
                # extra labelled cars and vans to retain the heavy examples.
                indices = indices[torch.randperm(len(indices), device=indices.device)[:4]]
            supervised.append(indices)
        chosen = torch.cat(supervised)
        exact, exact_labels = gt[chosen, :7], label_ids[chosen]
        jittered = _jitter_vehicle_boxes(exact)
        jitter_valid = in_bev_range(jittered, cfg)
        decoded_labels = _decoded_example_labels(candidates, gt, label_ids)
        decoded_valid = decoded_labels >= 0
        sampled_boxes.append(torch.cat((exact, jittered[jitter_valid], candidates[decoded_valid])))
        sampled_labels.append(torch.cat((exact_labels, exact_labels[jitter_valid], decoded_labels[decoded_valid])))
    return sampled_boxes, sampled_labels


def heavy_region_classification_loss(logits, labels, *, distributed_batch=False):
    """Average over represented classes, with globally consistent DDP weights."""
    scores = torch.cat(logits).float()
    targets = torch.cat(labels)
    classes = len(REGION_CLASSES)
    counts = torch.bincount(targets, minlength=classes)
    errors = F.cross_entropy(scores, targets, reduction='none')
    sums = errors.new_zeros(classes).scatter_add_(0, targets, errors)
    world = 1
    if distributed_batch:
        dist.all_reduce(counts)
        world = dist.get_world_size()
    return world * (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
