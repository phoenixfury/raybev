"""Training-only visual polarity supervision with a frozen RayBEV reference."""

from collections import defaultdict
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .detection import detection_scores, metric_to_cell
from .near24 import assemble_outputs


def load_polarity_targets(path, dataset, provenance, reference_sha):
    document = json.loads(path.read_text())
    hashes = ('train_annotations_sha256', 'source_calibration_sha256', 'canonical_calibration_sha256')
    if (document['version'] != 'near24_polarity_v1' or
            any(document[key] != provenance[key] for key in hashes) or
            document['source_checkpoint_sha256'] != reference_sha):
        raise ValueError('Polarity targets must match the TRAIN labels, calibration and reference')
    rows = {str(row['token']): (i, row) for i, row in enumerate(dataset.rows)}
    result = defaultdict(dict)
    for entry in document['targets']:
        token = entry['token']
        frame, row = rows[token]
        raw = entry['raw_index']
        source = np.flatnonzero(np.asarray(dataset.box_source_indices[frame]) == raw)
        if len(source) != 1 or row['metainfo']['temporal_split'] != 'train':
            raise ValueError(f'Invalid polarity source {token}:{raw}')
        index = int(source[0])
        box = dataset.boxes[frame][index]
        heading = float(box[6])
        cosine = math.cos(heading)
        direction = 1 if cosine >= math.sqrt(.5) else -1 if cosine <= -math.sqrt(.5) else 0
        weight = float(entry['weight'])
        if (int(box[7]) != 0 or index in result[token] or direction != entry['direction'] or
                abs(heading - float(entry['yaw'])) > 1e-6 or not math.isfinite(weight) or weight <= 0):
            raise ValueError(f'Invalid polarity target {token}:{raw}')
        result[token][index] = (weight, direction)
    mass = defaultdict(float)
    for frame in result.values():
        for weight, direction in frame.values():
            mass[direction] += weight
    if not (mass[1] and mass[-1]):
        raise ValueError('Both longitudinal target groups are required')
    # Normalize on the epoch population rather than per mini-batch, where
    # the common sign would otherwise receive more updates when a sign is absent.
    balance = {-1: .5, 1: .5, 0: .25}
    return {token: {index: weight * balance[direction] * len(result) / mass[direction]
                    for index, (weight, direction) in frame.items()}
            for token, frame in result.items()}


def _samples(boxes, tokens, manifest, cfg):
    """Use labeled cells once and skip any ownership collisions."""
    locations, values, visual_weights = [], [], []
    for batch, (labels, token) in enumerate(zip(boxes, tokens)):
        row, col = metric_to_cell(labels[:, 0], labels[:, 1], cfg)
        cells = torch.stack(((row + .5).floor(), (col + .5).floor()), dim=1).long()
        cells[:, 0].clamp_(0, cfg.bev_height - 1)
        cells[:, 1].clamp_(0, cfg.bev_width - 1)
        candidate = manifest.get(token, {})
        pairs = cells.tolist()
        unique, multiplicity = np.unique(pairs, axis=0, return_counts=True) if pairs else ([], [])
        counts = {tuple(cell): n for cell, n in zip(unique, multiplicity)}
        for index, (r, c) in enumerate(pairs):
            box = labels[index]
            if counts[r, c] != 1 or int(box[7]) < 0:
                continue
            locations.append((batch, r, c))
            values.append(float(box[6]))
            visual_weights.append(candidate.get(index, 0.))
    return locations, values, visual_weights


def polarity_loss(outputs, reference, boxes, tokens, manifest, cfg):
    """Directed BCE and refit guards. The loss has no inference-time inputs."""
    front = outputs[6].float()
    seed_front = reference[6].float()
    locations, yaw, weights = _samples(boxes, tokens, manifest, cfg)
    zero = front.sum() * 0.
    cue = guard = preserve = zero
    if locations:
        b, row, col = torch.tensor(locations, device=front.device).unbind(1)
        axis = reference[4][b, :, row, col].float()
        angle = .5 * torch.atan2(axis[:, 0], axis[:, 1])
        unit = torch.stack((angle.sin(), angle.cos()), dim=1)
        current = front[b, :, row, col]
        old = seed_front[b, :, row, col]
        sign = (front.new_tensor(yaw) - angle).cos()
        target = sign.sign()
        alignment = sign.abs() >= math.cos(math.pi / 4)
        signed_margin = 3. * (current * unit).sum(1) * target
        seed_margin = 3. * (old * unit).sum(1) * target
        weight = front.new_tensor(weights) * alignment
        cue = (weight * F.softplus(-signed_margin)).sum() / len(boxes)
        guard_mask = alignment & (seed_margin > 0)
        guard = ((seed_margin.clamp(0., .65) - signed_margin).relu().square() * guard_mask).sum()
        guard = guard / guard_mask.sum().clamp_min(1)
        preserve = ((current-old).square().sum(1) * (weight == 0)).mean()

    # Hold the original detector and unsigned axis at labeled cells and at
    # the original detector's peaks. A small dense term guards new peaks.
    focus = detection_scores(assemble_outputs(reference), cfg).amax(1) >= .07
    if locations:
        focus[b, row, col] = True
    den = focus.sum().clamp_min(1)
    anchor = zero
    for i in (0, 1, 2, 3, 4, 5, 7):
        diff = F.smooth_l1_loss(outputs[i].float(), reference[i].float(), beta=.15, reduction='none').mean(1)
        anchor = anchor + (diff * focus).sum() / den + .15 * diff.mean()
    loss = cue + 3. * guard + .5 * preserve + 10. * anchor
    return loss, {'polarity_visual': cue.detach(), 'polarity_guard': guard.detach(),
                  'polarity_other': preserve.detach(), 'polarity_detector_anchor': anchor.detach()}


def polarity_trial_gates(report, baseline):
    current = report['center24']
    car = current['joint']['classes']['car']
    heading = current['car_longitudinal_heading']
    far = report['20_to_24m']['joint']['classes']['car']
    forward, backward = heading['forward'], heading['backward']
    forward_accuracy = forward['polarity_accuracy'] or 0.
    backward_accuracy = backward['polarity_accuracy'] or 0.
    flip_rate = car['heading_flip_rate']
    return {
        'forward_loss_within_3_points': forward_accuracy >= baseline['forward_accuracy'] - .03,
        'backward_gain_at_least_15_points': backward_accuracy >= baseline['backward_accuracy'] + .15,
        'backward_matched_support_at_least_95_percent': backward['matches'] >= .95 * baseline['backward_matches'],
        'overall_flips_down_at_least_2_points': flip_rate is not None and flip_rate <= baseline['car_flip_rate'] - .02,
        'car_ap50_loss_within_1_point': (
            current['detection']['class_results']['car']['AP_by_distance']['0.5'] >= baseline['car_ap50'] - .01
            if 'car' in current['detection']['class_results'] else False),
        'car_center_p90_within_3_cm': (
            car['center_p90_m'] is not None and car['center_p90_m'] <= baseline['car_center_p90_m'] + .03),
        'at_most_5_fewer_far_full_poses': far['joint_tp'] >= baseline['far_full_poses'] - 5,
    }


def load_camera_polarity_views(path, targets):
    views = defaultdict(list)
    for row in json.loads(path.read_text())['camera_views']:
        grid = np.asarray(row['grid'], dtype=np.float32)
        scores = np.asarray(row['probability'], dtype=np.float32)
        weight = np.asarray(row['weight'], dtype=np.float32)
        if (row['token'] not in targets or row['camera'] not in range(4) or grid.shape != (5, 2) or
                scores.shape != (2,) or weight.shape != (2,) or
                not np.isfinite(grid).all() or np.abs(grid).max() > 1.01 or
                not ((scores >= 0) & (scores <= 1)).all() or
                not ((weight >= 0) & (weight <= 1.5)).all()):
            raise ValueError('Invalid per-camera polarity supervision')
        views[row['token']].append((row['camera'], grid, scores, weight))
    if not views:
        raise ValueError('Expected camera appearance cues for the encoder')
    return dict(views)


def camera_polarity_loss(features, head, tokens, views):
    indices, grids, probabilities, weights = [], [], [], []
    for b, token in enumerate(tokens):
        for camera, grid, probability, weight in views.get(token, ()):
            indices.append(b * 4 + camera)
            grids.append(grid)
            probabilities.append(probability)
            weights.append(weight)
    if not indices:
        # All ranks run the training-only head even if this batch has no cue.
        return head(features[0:1, :, 0, :5].float().flatten(1)).sum() * 0.
    grid = features.new_tensor(np.stack(grids), dtype=torch.float32)[:, None]
    samples = F.grid_sample(features[indices].float(), grid, align_corners=False)
    logits = head(samples.flatten(1))
    probability = logits.new_tensor(np.stack(probabilities))
    weight = logits.new_tensor(np.stack(weights))
    errors = F.binary_cross_entropy_with_logits(logits, probability, reduction='none')
    return (errors * weight).sum() / weight.sum().clamp_min(.5)
