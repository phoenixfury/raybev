"""Supervise heavy proposal quality at the validation center tolerance."""

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .near24_heavy_route import REGION_CLASSES
from .near24_metrics import MATCH_METERS


@torch.no_grad()
def heavy_quality_targets(regions, labels, batch_boxes):
    """Reward the closest same-class decoded centers inside the match radius."""
    if not len(regions) == len(labels) == len(batch_boxes):
        raise ValueError('Heavy quality supervision requires aligned batches')
    targets = []
    for boxes, classes, gt in zip(regions, labels, batch_boxes):
        if len(boxes) != len(classes):
            raise ValueError('Heavy quality supervision requires one label per proposal')
        boxes = boxes[:, :7].float()
        gt = gt.to(boxes, non_blocking=True)
        gt = gt[gt.isfinite().all(1) & (gt[:, 3:6] > 0).all(1)]
        if not len(gt):
            targets.append(boxes.new_zeros(len(boxes)))
            continue
        distances = torch.linalg.vector_norm(boxes[:, None, :2] - gt[None, :, :2], dim=-1)
        error, nearest = distances.nan_to_num(nan=float('inf')).min(dim=1)
        truth = gt[nearest, 7]
        matched_class = ((classes == 0) & (truth == REGION_CLASSES[0])
                         | (classes == 1) & (truth == REGION_CLASSES[1]))
        valid_box = boxes.isfinite().all(1) & (boxes[:, 3:6] > 0).all(1)
        matched = matched_class & valid_box & (error <= MATCH_METERS)
        # Keep near-boundary true positives useful, while distinguishing them
        # from tighter boxes and giving misses a hard zero target.
        targets.append(torch.where(matched, torch.exp(-error / MATCH_METERS), 0.))
    return targets


def heavy_quality_loss(logits, targets, labels, *, distributed_batch=False):
    """Balance valid truck centers, valid bus centers and rejected proposals."""
    scores = torch.cat(logits).reshape(-1).float()
    target = torch.cat(targets).float()
    classes = torch.cat(labels)
    groups = torch.where(target > 0., classes, 2)
    counts = torch.bincount(groups, minlength=3)
    errors = F.binary_cross_entropy_with_logits(scores, target, reduction='none')
    sums = errors.new_zeros(3).scatter_add_(0, groups, errors)
    world = 1
    if distributed_batch:
        dist.all_reduce(counts)
        world = dist.get_world_size()
    return world * (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
