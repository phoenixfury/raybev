"""Fixed center-radius protocol for training selection and TIDL comparisons."""

import math

import numpy as np

from .config import CLASSES
from .metrics import evaluate_detections
from .rosa_dataset import parse_box_annotations


SCORE_THRESHOLD = .1
MATCH_METERS = .5
JOINT_YAW_DEGREES = 30
JOINT_DIMENSION_RATIO = 1.25
MIN_GT_FOR_QUANTIZATION_GATE = 30


def track_keys(dataset):
    keys = []
    for row, indices in zip(dataset.rows, dataset.box_source_indices):
        ids = row['annos'].get('gt_ids')
        sequence = str(row['metainfo']['sequence_id'])
        frame = []
        for index in indices:
            value = str(ids[index]).strip() if ids is not None else ''
            valid = value.lower() not in ('', 'none', 'nan', 'unknown') and not value.startswith('-')
            frame.append((sequence, value) if valid else None)
        keys.append(frame)
    return keys


def footprint_mask(boxes, radius):
    x, y, length, width, yaw = (boxes[:, index] for index in (0, 1, 3, 4, 6))
    c, s = np.cos(yaw), np.sin(yaw)
    u = np.maximum(np.abs(c*x + s*y) - length/2, 0)
    v = np.maximum(np.abs(c*y - s*x) - width/2, 0)
    return np.hypot(u, v) <= radius


def footprint_boundary(dataset, radius=24.):
    """Audit label coverage outside the center grid independently of training targets."""
    prepared = dataset.annotation.get('near24_annotations')
    if prepared and prepared['center_radius_m'] == radius:
        return prepared['classes']
    counts = np.zeros((2, len(CLASSES)), dtype=np.int64)
    for row in dataset.rows:
        boxes = parse_box_annotations(row, dataset.box_frame, dataset.T_base_clidar,
                                      dataset.z_reference).numpy()
        footprint = footprint_mask(boxes, radius)
        outside = np.abs(boxes[:, :2]).max(axis=1) > radius
        classes = boxes[:, 7].astype(int)
        counts[0] += np.bincount(classes[footprint], minlength=len(CLASSES))
        counts[1] += np.bincount(classes[footprint & outside], minlength=len(CLASSES))
    return {
        name: {'footprint_intersects': int(inside), 'center_outside_square': int(outside)}
        for name, inside, outside in zip(CLASSES, *counts)
    }


def _range(boxes, lower, upper):
    distance = np.linalg.norm(boxes[:, :2], axis=1)
    return (distance > lower) & (distance <= upper)


def _match(predictions, truth, class_aware, threshold=SCORE_THRESHOLD):
    matches, used = {}, set()
    confident = np.flatnonzero(predictions[:, 8] >= threshold)
    for index in confident[np.argsort(-predictions[confident, 8], kind='stable')]:
        box = predictions[index]
        distances = np.linalg.norm(truth[:, :2] - box[:2], axis=1)
        candidates = np.flatnonzero(distances <= MATCH_METERS)
        candidates = [j for j in candidates if j not in used and
                      (not class_aware or int(box[7]) == int(truth[j, 7]))]
        if candidates:
            nearest = min(candidates, key=distances.__getitem__)
            matches[index] = nearest
            used.add(nearest)
    return matches


def center_precision_sweep(predictions, truth, *, max_threshold_percent=50):
    """Count 50 cm matches over score prefixes of the same greedy assignment."""
    percentages = range(1, max_threshold_percent + 1)
    scores = np.asarray(percentages, dtype=np.float32) / 100
    splits = ('center24', '20_to_24m')
    matched = np.zeros((2, len(CLASSES), len(scores)), dtype=np.int64)
    predicted = np.zeros_like(matched)
    support = np.zeros((2, len(CLASSES)), dtype=np.int64)
    for ps, gs in zip(predictions, truth):
        ps = ps[_range(ps, -1., 24.)]
        gs = gs[_range(gs, -1., 24.)]
        labels = ps[:, 7].astype(int)
        truth_labels = gs[:, 7].astype(int)
        active = ps[:, 8, None] >= scores
        assignments = _match(ps, gs, class_aware=True, threshold=.01)
        detections = np.array(list(assignments), dtype=int)
        paired = np.array(list(assignments.values()), dtype=int)
        truth_ring = _range(gs, 20., 24.)
        prediction_ring = _range(ps, 20., 24.)
        prediction_ring[detections] = truth_ring[paired]
        for split, (gt_keep, pred_keep) in enumerate((
                (np.ones(len(gs), bool), np.ones(len(ps), bool)), (truth_ring, prediction_ring))):
            support[split] += np.bincount(truth_labels[gt_keep], minlength=len(CLASSES))
            np.add.at(predicted[split], labels[pred_keep], active[pred_keep])
            hits = detections[gt_keep[paired]]
            np.add.at(matched[split], labels[hits], active[hits])
    return dict(thresholds=[value / 100 for value in percentages],
                splits={split: {name: dict(gt_count=int(support[i, j]),
                                            predicted=predicted[i, j].tolist(),
                                            matched=matched[i, j].tolist())
                                for j, name in enumerate(CLASSES)} for i, split in enumerate(splits)})


def _joint(predictions, truth, matches, gt_masks, prediction_masks, keys):
    groups = [dict(gt=0, pred=0, joint=0, xy=[], yaw=[], dimensions=[], confidence=[], tracks=set())
              for _ in CLASSES]
    for ps, gs, assignment, gt_mask, pred_mask, frame_keys in zip(
            predictions, truth, matches, gt_masks, prediction_masks, keys):
        for idx in np.flatnonzero(gt_mask):
            group = groups[int(gs[idx, 7])]
            group['gt'] += 1
            if frame_keys[idx] is not None:
                group['tracks'].add(frame_keys[idx])
        for idx in np.flatnonzero(ps[:, 8] >= SCORE_THRESHOLD):
            gt = assignment.get(idx)
            if not (pred_mask[idx] if gt is None else gt_mask[gt]):
                continue
            pred = ps[idx]
            group = groups[int(pred[7])]
            group['pred'] += 1
            if gt is None:
                continue
            box = gs[gt]
            delta = pred[6] - box[6]
            yaw = abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))
            ratios = np.maximum(pred[3:6]/box[3:6], box[3:6]/pred[3:6])
            group['xy'].append(float(np.linalg.norm(pred[:2] - box[:2])))
            group['dimensions'].append(np.abs(pred[3:6] - box[3:6]))
            group['yaw'].append(yaw)
            group['confidence'].append(pred[9])
            group['joint'] += int(yaw <= JOINT_YAW_DEGREES and ratios.max() <= JOINT_DIMENSION_RATIO)
    rows = {}
    for name, group in zip(CLASSES, groups):
        gt, pred, joint = (group[key] for key in ('gt', 'pred', 'joint'))
        xy, yaw, confidence = (np.asarray(group[key]) for key in ('xy', 'yaw', 'confidence'))
        reliability = {}
        for threshold in (.25, .5, .75):
            keep = confidence >= threshold
            reliability[str(threshold)] = {
                'matched_coverage': float(keep.mean()) if len(yaw) else None,
                'gt_coverage': int(keep.sum()) / max(gt, 1),
                'flip_rate': float((yaw[keep] > 90).mean()) if keep.any() else None,
            }
        rows[name] = dict(
            gt_count=gt, distinct_tracks=len(group['tracks']), prediction_count=pred, matched_count=len(xy),
            recall_at_0_5m=len(xy)/gt if gt else None, precision_at_0_5m=len(xy)/pred if pred else None,
            joint_tp=joint, joint_fp=pred-joint, joint_fn=gt-joint,
            full_pose_recall=joint/gt if gt else None,
            joint_F1=2*joint/max(gt+pred, 1),
            center_mean_m=float(xy.mean()) if len(xy) else None,
            center_p90_m=float(np.quantile(xy, .90)) if len(xy) else None,
            dimension_mae_m=np.mean(group['dimensions'], axis=0).tolist() if len(xy) else None,
            axis_error_deg=float(np.minimum(yaw, 180-yaw).mean()) if len(yaw) else None,
            heading_mean_deg=float(yaw.mean()) if len(yaw) else None,
            heading_p90_deg=float(np.quantile(yaw, .90)) if len(yaw) else None,
            heading_flip_rate=float((yaw > 90).mean()) if len(yaw) else None,
            heading_confidence_coverage=reliability,
        )
    present = [row['joint_F1'] for row in rows.values() if row['gt_count']]
    denominator = sum(g['gt'] + g['pred'] for g in groups)
    return dict(classes=rows, macro_joint_F1=float(np.mean(present)) if present else None,
                micro_joint_F1=2*sum(g['joint'] for g in groups)/max(denominator, 1))


def _ap(predictions, truth):
    if not any(len(boxes) for boxes in truth):
        return {'status': 'no_ground_truth', 'mAP': None, 'class_results': {}}
    result = evaluate_detections([p[:, :9] for p in predictions], truth, SCORE_THRESHOLD,
                                 extra_distances=(.25,))
    active = result['active_classes']
    tight = {str(distance): float(np.mean([
        result['class_results'][name]['AP_by_distance'][str(distance)] for name in active
    ])) for distance in (.25, .5)}
    result['tight_macro_AP_by_distance'] = tight
    result['tight_macro_AP'] = sum(tight.values())/len(tight)
    return result


def _car_longitudinal_heading(predictions, truth, matches):
    """Measure ego-forward and ego-backward cars separately after center matching."""
    rows = {name: dict(labels=0, matches=0, correct_polarity=0, within_30=0, ranked=[])
            for name in ('forward', 'backward')}
    minimum_alignment = math.cos(math.pi / 4)
    for ps, gs, pairs in zip(predictions, truth, matches):
        along_ego = np.cos(gs[:, 6])
        for name, sign in (('forward', 1), ('backward', -1)):
            row = rows[name]
            group = (gs[:, 7] == 0) & (sign * along_ego >= minimum_alignment)
            row['labels'] += int(group.sum())
            for detection, target in pairs.items():
                if not group[target]:
                    continue
                yaw = float(ps[detection, 6])
                row['matches'] += 1
                correct = int(sign * math.cos(yaw) > 0.)
                within_30 = int(math.cos(yaw - gs[target, 6]) >= math.cos(math.pi / 6))
                row['correct_polarity'] += correct
                row['within_30'] += within_30
                row['ranked'].append((float(ps[detection, 8]), correct, within_30))
    for row in rows.values():
        row['polarity_accuracy'] = (row['correct_polarity'] / row['matches']
                                    if row['matches'] else None)
        row['heading_recall_within_30'] = (row['within_30'] / row['labels'] if row['labels'] else None)
        ranked = sorted(row.pop('ranked'), key=lambda match: -match[0])
        row['at_fixed_detection_recall'] = {}
        for recall in (.25, .50, .75):
            n = math.ceil(row['labels'] * recall)
            row['at_fixed_detection_recall'][str(recall)] = (
                dict(polarity_accuracy=sum(match[1] for match in ranked[:n]) / n,
                     within_30_accuracy=sum(match[2] for match in ranked[:n]) / n,
                     matches=n, actual_recall=n / row['labels'])
                if 0 < n <= len(ranked) else None
            )
    return rows


def _forward_heading_track(predictions, truth, matches, keys, track):
    groups = {group: dict(correct=0, matches=0, labels=0) for group in ('focus', 'others')}
    for ps, gs, pairs, frame_keys in zip(predictions, truth, matches, keys):
        forward = (gs[:, 7] == 0) & (np.cos(gs[:, 6]) >= math.sqrt(.5))
        group_by_box = ['focus' if key == track else 'others' for key in frame_keys]
        for g in np.flatnonzero(forward):
            groups[group_by_box[g]]['labels'] += 1
        for d, g in pairs.items():
            if forward[g]:
                result = groups[group_by_box[g]]
                result['matches'] += 1
                result['correct'] += int(math.cos(ps[d, 6]) > 0.)
    return dict(track=list(track), **groups)


def heavy_proposal_recall(predictions, truth):
    """Objectness-only peak coverage within 50 cm, before classification and NMS."""
    labels = ('truck', 'bus')
    classes = np.array([CLASSES.index(name) for name in labels])
    thresholds = (.05, .10, .20)
    support = np.zeros(len(labels), dtype=int)
    hits = np.zeros((len(labels), len(thresholds)), dtype=int)
    for ps, gs in zip(predictions, truth):
        targets = gs[np.isin(gs[:, 7], classes)]
        counts = targets[:, 7, None] == classes
        support += counts.sum(0)
        if len(ps) and len(targets):
            close = np.linalg.norm(targets[:, None, :2] - ps[None, :, :2], axis=2) <= MATCH_METERS
            for col, threshold in enumerate(thresholds):
                found = (close & (ps[None, :, 8] >= threshold)).any(1)
                hits[:, col] += (counts & found[:, None]).sum(0)
    return {name: dict(gt_count=int(n), hits={str(thr): int(k) for thr, k in zip(thresholds, row)})
            for name, n, row in zip(labels, support, hits)}


def evaluate_near24(predictions, truth, keys=None, training_keys=None, *, forward_heading_track=None):
    """Match once before radius/identity slicing for joint scores and confusion."""
    if len(predictions) != len(truth) or not len(truth):
        raise ValueError('Require paired prediction and GT frames')
    if keys is None:
        keys = [[None] * len(boxes) for boxes in truth]
    if len(keys) != len(truth) or any(len(k) != len(g) for k, g in zip(keys, truth)):
        raise ValueError('Track keys must align with GT boxes')
    predictions = [np.asarray(ps).reshape(-1, 10) for ps in predictions]
    predictions = [ps[_range(ps, -1., 24.)] for ps in predictions]
    truth = [np.asarray(gs).reshape(-1, 8) for gs in truth]
    inside = [_range(gs, -1., 24.) for gs in truth]
    keys = [[key for key, keep in zip(frame, mask) if keep] for frame, mask in zip(keys, inside)]
    truth = [gs[mask] for gs, mask in zip(truth, inside)]
    matches = [_match(ps, gs, class_aware=True) for ps, gs in zip(predictions, truth)]
    report = dict(center_radius_m=24., operational_score=SCORE_THRESHOLD, joint_match_m=MATCH_METERS,
                  joint_yaw_degrees=JOINT_YAW_DEGREES, joint_dimension_ratio=JOINT_DIMENSION_RATIO)
    for name, lower in (('center24', -1.), ('20_to_24m', 20.)):
        gt_keep = [_range(gs, lower, 24.) for gs in truth]
        pred_keep = [_range(ps, lower, 24.) for ps in predictions]
        report[name] = {
            'detection': _ap([ps[m] for ps, m in zip(predictions, pred_keep)],
                             [gs[m] for gs, m in zip(truth, gt_keep)]),
            'joint': _joint(predictions, truth, matches, gt_keep, pred_keep, keys),
        }
        if training_keys is not None:
            unseen = [keep & np.asarray([k is not None and k not in training_keys for k in frame], dtype=bool)
                      for keep, frame in zip(gt_keep, keys)]
            report[name]['unseen_track_joint'] = _joint(predictions, truth, matches, unseen, pred_keep, keys)
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for ps, gs in zip(predictions, truth):
        for pred, gt in _match(ps, gs, class_aware=False).items():
            confusion[int(gs[gt, 7]), int(ps[pred, 7])] += 1
    report['center24']['geometry_matched_confusion'] = dict(
        classes=CLASSES, counts_gt_rows_prediction_columns=confusion.tolist())
    report['center24']['car_longitudinal_heading'] = _car_longitudinal_heading(predictions, truth, matches)
    if forward_heading_track is not None:
        report['forward_heading_track'] = _forward_heading_track(
            predictions, truth, matches, keys, tuple(forward_heading_track))
    return report


def selection_key(report):
    overall = report['center24']
    joint = overall['joint']
    scores = [joint['macro_joint_F1'], joint['micro_joint_F1']]
    if overall.get('unseen_track_joint', {}).get('macro_joint_F1') is not None:
        scores.append(overall['unseen_track_joint']['macro_joint_F1'])
    joint_score = 0. if not all(scores) else len(scores)/sum(1/score for score in scores)
    return joint_score, overall['detection'].get('tight_macro_AP', 0.)


def compare_quantized(fp32, quantized):
    """Apply the existing V4 task-loss thresholds to represented 24 m classes."""
    reference = fp32['center24']['detection']['class_results']
    candidate = quantized['center24']['detection']['class_results']
    thresholds = dict(ap_drop=.02, ase_increase=.02, heading_increase_deg=5.)
    rows = {}
    for name in CLASSES:
        ref, actual = reference.get(name, {}), candidate.get(name, {})
        count = ref.get('gt_count', 0)
        if count != actual.get('gt_count', 0):
            raise ValueError('Quantization evaluation must share the same ground truth')
        row = rows[name] = {'gt_count': count, 'status': 'insufficient_ground_truth'}
        if count >= MIN_GT_FOR_QUANTIZATION_GATE:
            row.update(ap_drop=ref['AP']-actual['AP'], ase_increase=actual['ASE']-ref['ASE'],
                       heading_increase_deg=math.degrees(actual['AOE']-ref['AOE']))
            have_matches = ref['heading_matches'] > 0 and actual['heading_matches'] > 0
            passed = have_matches and all(row[key] <= limit for key, limit in thresholds.items())
            row['status'] = 'pass' if passed else 'fail'
    supported = [row for row in rows.values() if row['status'] != 'insufficient_ground_truth']
    return dict(thresholds=thresholds, min_ground_truth=MIN_GT_FOR_QUANTIZATION_GATE, classes=rows,
                supported_classes_pass=bool(supported) and all(row['status'] == 'pass' for row in supported))
