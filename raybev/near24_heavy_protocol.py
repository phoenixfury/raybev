"""TRAIN-only calibration and signed-heading evidence for the heavy route."""

import copy
from collections import defaultdict
import hashlib
import json
import math

import numpy as np


HEAVY_CLASSES = (('truck', 3), ('bus', 5))
CALIBRATION_SEQUENCE = '09_16_09_58_56'
# Previous route's full validation false positives at score .10, over 1034 frames.
REFERENCE_FALSE_POSITIVES = (174, 96)
REFERENCE_FRAMES = 1034


def split_heavy_calibration(dataset, sequence=CALIBRATION_SEQUENCE):
    """Hold out a whole TRAIN sequence from optimization of the new route."""
    partitions = ([], [])
    for index, row in enumerate(dataset.rows):
        partitions[int(row['metainfo']['sequence_id'] == sequence)].append(index)
    subsets = []
    for indices in partitions:
        subset = copy.copy(dataset)
        for field in ('rows', 'boxes', 'ignore_boxes', 'box_source_indices'):
            values = getattr(dataset, field)
            setattr(subset, field, [values[i] for i in indices])
        subsets.append(subset)
    training, calibration = subsets
    calibration.augment = False
    if not len(training) or not len(calibration):
        raise ValueError(f'Both optimization and {sequence} calibration require TRAIN frames')
    tokens = '\n'.join(str(row['token']) for row in calibration.rows)
    return training, calibration, dict(sequence=sequence, frames=len(calibration),
                                       tokens_sha256=hashlib.sha256(tokens.encode()).hexdigest())


def heavy_motion_facing(dataset, audit_path, supported_centers, existing):
    """Give signed heavy supervision only where LiDAR track motion corroborates yaw."""
    tracks = defaultdict(list)
    with audit_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            identity = (str(row['token']), int(row['index']), str(row['sequence']),
                        str(row['track']), row['class_name'])
            if identity in supported_centers:
                tracks[identity[2:]].append((row, identity[:2]))
    verified = set()
    for observations in tracks.values():
        observations.sort(key=lambda item: item[0]['time_ns'])
        times = np.asarray([row['time_ns'] for row, _ in observations], dtype=np.int64)
        points = np.asarray([row['world_xy'] for row, _ in observations])
        for index, (row, key) in enumerate(observations):
            dt = (times - times[index]) * 1.e-9
            window = (np.abs(dt) >= .5) & (np.abs(dt) <= 2.5)
            if not window.any():
                continue
            velocity = (points[window] - points[index]) / dt[window, None]
            yaw = row['world_yaw']
            speed = np.linalg.norm(velocity, axis=1)
            aligned = velocity @ np.asarray([math.cos(yaw), math.sin(yaw)])
            if ((speed >= 1.5) & (aligned >= speed * math.cos(math.radians(25)))).all():
                verified.add(key)
    counts = dict.fromkeys((name for name, _ in HEAVY_CLASSES), 0)
    by_token = {}
    existing = existing or {}
    names = {class_id: name for name, class_id in HEAVY_CLASSES}
    for row, boxes, indices, ignored in zip(dataset.rows, dataset.boxes,
                                            dataset.box_source_indices, dataset.ignore_boxes):
        token = str(row['token'])
        weights = list(existing.get(token, [1.] * len(boxes) + [0.] * len(ignored)))
        for index, (box, raw_index) in enumerate(zip(boxes, indices)):
            name = names.get(int(box[7]))
            if name is not None:
                weights[index] = float((token, int(raw_index)) in verified)
                counts[name] += int(weights[index])
        by_token[token] = weights
    return by_token, counts


def calibrate_heavy_scores(records):
    """Calibrate the score of final merged detections from a TRAIN holdout."""
    if not records:
        raise ValueError('Heavy score calibration requires TRAIN predictions')
    floors = []
    report = {}
    for (name, class_id), reference_fp in zip(HEAVY_CLASSES, REFERENCE_FALSE_POSITIVES):
        truth = [boxes[boxes[:, 7] == class_id, :2] for _, boxes in records]
        # Stable ordering matches the greedy detector metric within each frame.
        candidates = [(float(row[8]), frame, row[:2])
                      for frame, (predictions, _) in enumerate(records)
                      for row in predictions[predictions[:, 7] == class_id]]
        candidates.sort(key=lambda row: -row[0])
        max_fp = reference_fp * len(records) // REFERENCE_FRAMES
        used = [np.zeros(len(boxes), dtype=bool) for boxes in truth]
        hits = false = 0
        floor = 0.
        index = 0
        while index < len(candidates):
            score = candidates[index][0]
            start_hits, start_false = hits, false
            while index < len(candidates) and candidates[index][0] == score:
                _, frame, center = candidates[index]
                distances = np.linalg.norm(truth[frame] - center, axis=1)
                distances[used[frame]] = np.inf
                closest = distances.argmin() if len(distances) else None
                if closest is not None and distances[closest] <= .5:
                    used[frame][closest] = True
                    hits += 1
                else:
                    false += 1
                index += 1
            if false > max_fp:
                floor = score
                hits, false = start_hits, start_false
                break
        floors.append(floor)
        report[name] = dict(score_floor=floor, budget=max_fp, matched=hits,
                            false_positives=false, gt_count=sum(map(len, truth)),
                            positive_support=any(len(boxes) for boxes in truth))
    return tuple(floors), dict(frames=len(records), classes=report)


def heavy_matched_fp_report(sweep, validation_frames):
    """Compare the validation score curve at the reference class FP budgets."""
    result = {}
    for (name, _), reference_fp in zip(HEAVY_CLASSES, REFERENCE_FALSE_POSITIVES):
        budget = math.floor(reference_fp * validation_frames / REFERENCE_FRAMES)
        row = sweep['splits']['center24'][name]
        eligible = [(matched, predicted - matched, score) for predicted, matched, score in
                    zip(row['predicted'], row['matched'], sweep['thresholds'])
                    if predicted - matched <= budget]
        matches, false_positives, threshold = max(eligible, default=(0, 0, None))
        result[name] = dict(budget=budget, matched=matches, false_positives=false_positives,
                            gt_count=row['gt_count'], curve_score_threshold=threshold)
    return result


def exact_kitti360_heavy_report(predictions, truth, track_keys):
    """Use actual score ties, then distinguish scarce-track evidence."""
    # The pinned KITTI-360 labels are already center-clipped. Match the
    # center-radius prediction filter used by the ordinary precision sweep.
    records = [(boxes[np.linalg.norm(boxes[:, :2], axis=1) <= 24.], gt)
               for boxes, gt in zip(predictions, truth)]
    floors, report = calibrate_heavy_scores(records)
    results = {}
    for (name, class_id), floor in zip(HEAVY_CLASSES, floors):
        tracks = {key for labels, keys in zip(truth, track_keys) for box, key in zip(labels, keys)
                  if key is not None and int(box[7]) == class_id}
        row = report['classes'][name]
        results[name] = dict(budget=row['budget'], matched=row['matched'],
                             false_positives=row['false_positives'], gt_count=row['gt_count'],
                             distinct_tracks=len(tracks), score_exclusive_floor=floor,
                             selection_supported=len(tracks) >= 3)
    return results
