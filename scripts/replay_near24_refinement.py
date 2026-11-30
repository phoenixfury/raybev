#!/usr/bin/env python3
"""Compare causal near24 refinements on cached detections and poses."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.config import CLASSES
from raybev.near24_metrics import _joint, _match, _range, center_precision_sweep
from raybev.near24_refinement import Near24Refiner, apply_profile


PROFILES = {
    'baseline': {},
    'duplicates': {'duplicates': True},
    'motion': {'heading': 'motion'},
    'course': {'heading': 'course'},
    'consensus': {'heading': 'consensus'},
    'center': {'center': True},
    'stationary': {'center': 'stationary'},
    'confirm85': {'unconfirmed_scale': .85},
    'confirm70': {'unconfirmed_scale': .70},
}


def read_capture(directory):
    rows = []
    metadata = None
    for path in sorted(directory.glob('[0-9]*.jsonl')):
        with path.open() as stream:
            header = json.loads(next(stream))
            if metadata is not None and metadata != header:
                raise ValueError('Capture shard provenance differs')
            metadata = header
            rows.extend(json.loads(line) for line in stream)
    rows.sort(key=lambda row: row['frame'])
    if not metadata or [r['frame'] for r in rows] != list(range(metadata['total_frames'])):
        raise ValueError('Incomplete or duplicate frame captures')
    return metadata, rows


def replay(rows, profiles):
    results = {name: {} for name in profiles}
    timings = []
    tracker = Near24Refiner()
    for row in sorted(rows, key=lambda r: (r['sequence'], r['time_ns'], r['frame'])):
        raw = np.asarray(row['predictions'], dtype=np.float32).reshape(-1, 10)
        start = perf_counter()
        evidence = tracker.update(raw, row['sequence'], row['time_ns'], row['pose'])
        timings.append((perf_counter() - start) * 1000)
        for name, profile in profiles.items():
            results[name][row['frame']] = apply_profile(raw, evidence, profile)
    return {name: [predictions[r['frame']] for r in rows] for name, predictions in results.items()}, timings


def metric_report(predictions, truth):
    frames = [[None] * len(boxes) for boxes in truth]
    ps = [boxes[_range(boxes, -1., 24.)] for boxes in predictions]
    truth_keep = [_range(boxes, -1., 24.) for boxes in truth]
    gs = [boxes[keep] for boxes, keep in zip(truth, truth_keep)]
    keys = [key[:len(boxes)] for key, boxes in zip(frames, gs)]
    matches = [_match(pred, gt, class_aware=True) for pred, gt in zip(ps, gs)]
    return {name: _joint(ps, gs, matches, [_range(g, low, 24.) for g in gs],
                         [_range(p, low, 24.) for p in ps], keys)['classes']
            for name, low in (('all', -1.), ('outer', 20.))}


def paired_errors(reference, candidate, truth):
    stats = defaultdict(list)
    for ps, qs, target in zip(reference, candidate, truth):
        def paired(boxes):
            keep = boxes[_range(boxes, -1., 24.)]
            return {gt: keep[det] for det, gt in _match(keep, target, class_aware=True).items()}
        original, refined = paired(ps), paired(qs)
        for idx in original.keys() & refined.keys():
            gt, old, new = target[idx], original[idx], refined[idx]
            angles = [abs(np.degrees(np.arctan2(np.sin(p[6] - gt[6]), np.cos(p[6] - gt[6]))))
                      for p in (old, new)]
            xy = [float(np.linalg.norm(p[:2] - gt[:2])) for p in (old, new)]
            stats[CLASSES[int(gt[7])]].append((xy[0], xy[1], angles[0], angles[1]))
    result = {}
    for name, samples in stats.items():
        x, y, a, b = np.asarray(samples).T
        result[name] = dict(count=len(samples), center_mae_m=[x.mean(), y.mean()],
                            center_p90_m=[np.quantile(x, .9), np.quantile(y, .9)],
                            yaw_mae_deg=[a.mean(), b.mean()], flips=[int((a > 90).sum()), int((b > 90).sum())])
    return result


def assess(rows, results, *, include_sweep=True):
    truth = [np.asarray(row['truth'], dtype=np.float32).reshape(-1, 8) for row in rows]
    groups = {name: dict(operating=metric_report(boxes, truth),
                         paired=paired_errors(results['baseline'], boxes, truth))
              for name, boxes in results.items()}
    if include_sweep:
        for name, boxes in results.items():
            groups[name]['sweep'] = center_precision_sweep(boxes, truth)
    return groups


def fit_radial_bias(rows):
    """Fit bounded car range bias using matched boxes from development drives."""
    bins = [[], [], []]
    for row in rows:
        boxes = np.asarray(row['predictions'], dtype=np.float32).reshape(-1, 10)
        truth = np.asarray(row['truth'], dtype=np.float32).reshape(-1, 8)
        for i, j in _match(boxes, truth, class_aware=True).items():
            if int(boxes[i, 7]) != 0:
                continue
            xy = boxes[i, :2]
            distance = np.linalg.norm(xy)
            if distance <= .01:
                continue
            band = min(2, int(distance // 8))
            bins[band].append(float((truth[j, :2] - xy) @ (xy / distance)))
    return dict(ranges_m=[4., 12., 20.],
                correction_m=[float(np.clip(.75 * np.median(values), -.12, .12))
                              if len(values) >= 100 else 0. for values in bins])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--profile', type=Path)
    args = parser.parse_args()
    metadata, rows = read_capture(args.capture)
    sequences = sorted({r['sequence'] for r in rows})
    cohorts = {'all': set(sequences), 'development': set(sequences[::2]), 'check': set(sequences[1::2])}
    if args.profile:
        profiles = {'baseline': {}, 'candidate': json.loads(args.profile.read_text())}
    else:
        profiles = dict(PROFILES)
        profiles['radial'] = {'radial_bias': fit_radial_bias(
            [row for row in rows if row['sequence'] in cohorts['development']])}
    results, timing = replay(rows, profiles)
    report = {}
    for name, selected in cohorts.items():
        indices = [i for i, row in enumerate(rows) if row['sequence'] in selected]
        if indices:
            report[name] = assess([rows[i] for i in indices],
                                  {profile: [boxes[i] for i in indices] for profile, boxes in results.items()})
    document = dict(metadata=metadata, sequences=sorted(sequences), profiles=profiles,
                    tracker_p95_ms=float(np.quantile(timing, .95)), metrics=report)
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
