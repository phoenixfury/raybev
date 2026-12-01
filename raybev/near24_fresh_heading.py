"""Training weights and GT-center diagnostics for fresh near24 runs."""

from collections import defaultdict
import math

import torch

from .detection import decode_heading
from .near24_metrics import track_keys


def balanced_facing_weights(dataset, verified, annotation_weights):
    """Balance verified longitudinal cues in range/view groups with both signs."""
    weights = {}
    strata = defaultdict(lambda: defaultdict(list))
    car_count = 0
    for row, boxes, ignored, tracks in zip(dataset.rows, dataset.boxes, dataset.ignore_boxes, track_keys(dataset)):
        token = str(row['token'])
        facing = list(annotation_weights.get(token, [1.] * len(boxes) + [0.] * len(ignored)))
        entries = verified.get(token, {})
        for index, (x, y, _, _, _, _, yaw, label) in enumerate(boxes.tolist()):
            if label != 0:
                continue
            quality = facing[index]
            facing[index] = 0.
            distance = math.hypot(x, y)
            if not quality or distance > 24.:
                continue
            car_count += 1
            if index not in entries:
                continue
            weight, direction = entries[index]
            if distance <= 12.:
                side = abs(math.cos(yaw - math.atan2(y, x))) <= math.cos(math.radians(40.))
                group = 'close side' if side else 'close other'
            else:
                group = '12–20 m' if distance < 20. else '20–24 m'
            strata[group][direction].append((token, index, min(weight, 1.5) * quality, tracks[index]))
        weights[token] = facing
    total = sum(item[2] for group in strata.values() for entries in group.values() for item in entries)
    if not total or not car_count:
        raise ValueError('No eligible verified car headings inside 24 m')
    # Existing quality weights already discount repeated frames of a track.
    # Cap compensation in small strata while keeping the two sign masses equal.
    scale = min(car_count / total, 4.)
    audit = {}
    for name, group in sorted(strata.items()):
        masses = {direction: sum(item[2] for item in entries) for direction, entries in group.items()}
        paired_mass = None
        if masses.get(1) and masses.get(-1):
            paired_mass = min((masses[1] + masses[-1]) / 2, 3 * min(masses[1], masses[-1]))
        audit[name] = {}
        for direction, entries in sorted(group.items()):
            factor = scale
            if direction and paired_mass is not None:
                factor *= paired_mass / masses[direction]
            for token, index, quality, _ in entries:
                weights[token][index] = quality * factor
            audit[name][direction] = dict(labels=len(entries), tracks=len({item[3] for item in entries}),
                                          weight_mass=round(masses[direction] * factor, 2))
    # Target maps store weights in [0, 1]. Restore their actual scale in the
    # car heading loss, leaving every other class's heading weight alone.
    car_scale = max(1., max(max(frame, default=0.) for frame in weights.values()))
    for row, boxes in zip(dataset.rows, dataset.boxes):
        facing = weights[str(row['token'])]
        for index in (boxes[:, 7] == 0).nonzero().flatten().tolist():
            facing[index] /= car_scale
    return weights, car_scale, audit


def gt_center_heading_counts(outputs, targets, cfg):
    """Score the front vector on the true axis, plus the decoded heading."""
    mask = targets[2][:, 0] & (targets[3][:, 0] == 0)
    direction = targets[1][:, 6:8].movedim(1, -1)[mask]
    axis = outputs[4].float().movedim(1, -1)[mask]
    front = outputs[6].float().movedim(1, -1)[mask]
    yaw = torch.atan2(direction[:, 0], direction[:, 1])
    predicted_yaw, _ = decode_heading(axis, front, cfg)
    axis_yaw = .5 * torch.atan2(axis[:, 0], axis[:, 1])
    signed_correct = (front * direction).sum(1) > 0.
    unsigned_hit = (axis_yaw - yaw).cos().abs() >= math.cos(math.pi / 6)
    directed_hit = (predicted_yaw - yaw).cos() >= math.cos(math.pi / 6)
    groups = torch.stack((direction[:, 1] >= math.sqrt(.5), direction[:, 1] <= -math.sqrt(.5)))
    flags = torch.stack((torch.ones_like(signed_correct), signed_correct, unsigned_hit, directed_hit))
    return (groups[:, None] & flags[None]).sum(dim=2)
