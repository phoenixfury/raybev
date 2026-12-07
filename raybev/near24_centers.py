"""Training targets for neighboring proposals on the near24 metric grid."""

import torch
from torch.nn import functional as F

from .detection import facing_vector_loss, loss_denominator


def neighborhood_targets(targets):
    """Assign each eligible axial neighbor to its closest labeled center."""
    _, regression, centers, _, background = targets[:5]
    batch, row, col = centers[:, 0].nonzero(as_tuple=True)
    offsets = row.new_tensor(((-1, 0), (1, 0), (0, -1), (0, 1)))
    r = row[:, None] + offsets[:, 0]
    c = col[:, None] + offsets[:, 1]
    h, w = centers.shape[-2:]
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    r, c = r.clamp(0, h - 1), c.clamp(0, w - 1)
    eligible = inside & background[batch[:, None], 0, r, c] & ~centers[batch[:, None], 0, r, c]
    offset = regression[batch, :2, row, col][:, None] - offsets
    owner, slot = eligible.nonzero(as_tuple=True)
    cell = (batch[owner] * h + r[owner, slot]) * w + c[owner, slot]
    # Sort by center distance first, so the stable sort by cell breaks ties
    # in favor of the closest label without letting a neighbor replace a center.
    distance_order = offset[owner, slot].square().sum(1).argsort(stable=True)
    order = distance_order[cell[distance_order].argsort(stable=True)]
    sorted_cells = cell[order]
    first = torch.ones_like(sorted_cells, dtype=torch.bool)
    first[1:] = sorted_cells[1:] != sorted_cells[:-1]
    owner, slot = owner[order[first]], slot[order[first]]
    nb, nr, nc = batch[owner], r[owner, slot], c[owner, slot]
    keep = background.clone()
    keep[nb, 0, nr, nc] = False
    return (*targets[:4], keep, *targets[5:]), (
        (batch, row, col), (nb, nr, nc), owner, slot, offset[owner, slot])


def neighborhood_loss(outputs, targets, neighbors, cfg, *, car_heading_scale=1., attention=None):
    cls, off, z, size, axis, quality, front, obj = outputs
    _, regression, centers, classes = targets[:4]
    primary, adjacent, owner, slot, desired_xy = neighbors
    b, r, c = primary
    nb, nr, nc = adjacent
    source = b[owner], r[owner], c[owner]
    target = regression[source[0], :, source[1], source[2]]
    category = classes[b, 0, r, c]
    category_neighbor = category[owner]
    count = loss_denominator(centers, cfg)
    class_weight = off.new_tensor(cfg.class_regression_weights, dtype=torch.float32)[category_neighbor]
    neighbor_count = torch.bincount(owner, minlength=len(b)).clamp_min(1)
    neighbor_weight = class_weight / neighbor_count[owner]
    pred_xy = off[nb, :, nr, nc].float()
    xy = F.smooth_l1_loss(pred_xy * cfg.bev_resolution, desired_xy * cfg.bev_resolution,
                         beta=.10, reduction='none').sum(1)
    yaw = torch.atan2(target[:, 6], target[:, 7])
    desired_axis = torch.stack(((2 * yaw).sin(), (2 * yaw).cos()), dim=1)
    geometry = torch.cat((z[nb, :, nr, nc], size[nb, :, nr, nc], axis[nb, :, nr, nc]), 1).float()
    pose = F.smooth_l1_loss(geometry, torch.cat((target[:, 2:6], desired_axis), 1),
                           reduction='none').sum(1)
    facing = facing_vector_loss(front[nb, :, nr, nc].float(), target[:, 6:8], cfg)
    if len(targets) >= 6:
        facing = facing * targets[5][source[0], 0, source[1], source[2]]
    if car_heading_scale != 1.:
        facing = facing * (1. + (car_heading_scale - 1.) * (category_neighbor == 0))
    cls_loss = F.cross_entropy(cls[nb, :, nr, nc].float(), category_neighbor, reduction='none')
    objectness = obj[nb, 0, nr, nc].float()
    error = ((pred_xy - desired_xy) * cfg.bev_resolution).norm(dim=1).detach()
    center_quality = torch.exp(-error / .25)
    qual_loss = F.binary_cross_entropy_with_logits(quality[nb, 0, nr, nc].float(),
                                                   center_quality, reduction='none')
    losses = 16. * xy + pose + facing + cls_loss + .5 * qual_loss + F.softplus(-objectness)
    support = (losses * neighbor_weight).sum() / count

    def log_score(locations, labels):
        bi, ri, ci = locations
        return (F.logsigmoid(obj[bi, 0, ri, ci].float())
                + cls[bi, :, ri, ci].float().log_softmax(dim=1).gather(1, labels[:, None])[:, 0]
                + cfg.quality_score_power * F.logsigmoid(quality[bi, 0, ri, ci].float()))

    primary_error = ((off[b, :, r, c].float() - regression[b, :2, r, c])
                     * cfg.bev_resolution).norm(dim=1).detach()
    scores = primary_error.new_full((len(b), 5), -1.e4)
    ranking = torch.full_like(scores, -1.e4)
    scores[:, 0] = log_score(primary, category)
    scores[owner, slot + 1] = log_score(adjacent, category_neighbor)
    ranking[:, 0] = -primary_error / .05
    ranking[owner, slot + 1] = -error / .05
    rank = F.kl_div(scores.log_softmax(dim=1), ranking.softmax(dim=1), reduction='sum') / count
    if attention is not None:
        gate_scores = torch.full_like(scores, -1.e4)
        gate_scores[:, 0] = attention[b, 0, r, c]
        gate_scores[owner, slot + 1] = attention[nb, 0, nr, nc]
        attention_rank = F.kl_div(gate_scores.log_softmax(dim=1), ranking.softmax(dim=1),
                                  reduction='sum') / count
        return support, rank, attention_rank
    return support, rank
