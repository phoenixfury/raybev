"""Training weights and GT-center diagnostics for fresh near24 runs."""

from collections import defaultdict
import json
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


def verified_heading_loss(outputs, targets, cfg, *, objects_per_frame=None):
    """Add a bounded-weight polarity term on verified car centers."""
    mask = targets[2][:, 0]
    front = outputs[6].float().movedim(1, -1)[mask]
    direction = targets[1][:, 6:8].movedim(1, -1)[mask]
    priority = targets[6][:, 0][mask]
    if objects_per_frame is None:
        objects_per_frame = cfg.mean_training_objects
    return (torch.nn.functional.softplus(-2. * (front * direction).sum(1)) * priority).sum() / (
        mask.shape[0] * objects_per_frame)


def heading_recovery_gates(report, reference):
    center = report['center24']
    direction = center['car_longitudinal_heading']
    forward = direction['forward']['polarity_accuracy'] or 0.
    backward = direction['backward']['polarity_accuracy'] or 0.
    car = center['joint']['classes']['car']
    ap = center['detection']['class_results'].get('car', {}).get('AP_by_distance', {}).get('0.5', 0.)
    far = report['20_to_24m']['joint']['classes']['car']['joint_tp']
    return {
        'forward_gain_at_least_2_points': forward >= reference['forward_accuracy'] + .02,
        'backward_loss_within_2_points': backward >= reference['backward_accuracy'] - .02,
        'backward_heading_hits_loss_at_most_5': direction['backward']['within_30'] >= reference['backward_hits'] - 5,
        'car_ap50_loss_within_1_point': ap >= reference['car_ap50'] - .01,
        'car_center_p90_within_2_cm': car['center_p90_m'] is not None and car['center_p90_m'] <= reference['car_p90_m'] + .02,
        'far_full_pose_loss_at_most_5': far >= reference['far_full_poses'] - 5,
    }


def load_mined_heading_weights(path, dataset, provenance, seed_sha, verified, verified_sha, annotation_weights):
    """Resolve mined TRAIN raw indices and check each against verified evidence."""
    data = json.loads(path.read_text())
    if (data['version'] != 'near24_hard_heading_v1' or data['checkpoint_sha256'] != seed_sha or
            data['train_annotations_sha256'] != provenance['train_annotations_sha256'] or
            data['verified_sha256'] != verified_sha):
        raise ValueError('Mined heading targets differ from the seed, TRAIN split, or verified evidence')
    rows = {str(row['token']): i for i, row in enumerate(dataset.rows)}
    weights = {}
    seen = set()
    mass = 0.
    for sample in data['targets']:
        token = sample['token']
        frame = rows[token]
        if token not in weights:
            weights[token] = [0.] * (len(dataset.boxes[frame]) + len(dataset.ignore_boxes[frame]))
        matched = (dataset.box_source_indices[frame] == sample['raw_index']).nonzero()[0]
        if len(matched) != 1:
            raise ValueError(f'Invalid mined source {token}:{sample["raw_index"]}')
        index = int(matched[0])
        weight = sample['weight']
        yaw = float(dataset.boxes[frame][index, 6])
        key = (token, index)
        if (verified.get(token, {}).get(index, (0., 0))[1] != 1 or not 0. < weight <= 1. or
                not abs(sample['yaw'] - yaw) <= 1e-6 or key in seen or
                not 0. <= sample['axis_deg'] <= 30. or
                not math.isfinite(sample['margin']) or sample['margin'] > .25):
            raise ValueError(f'Invalid or repeated mined direction {token}:{sample["raw_index"]}')
        seen.add(key)
        label_weights = annotation_weights.get(token)
        weight *= label_weights[index] if label_weights is not None else 1.
        weights[token][index] = weight
        mass += weight
    if mass <= 0.:
        raise ValueError('No usable mined TRAIN heading examples')
    return weights, mass / len(dataset)
