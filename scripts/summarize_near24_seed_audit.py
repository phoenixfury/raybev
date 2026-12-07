#!/usr/bin/env python3
"""Summarize validation misses and select hard, verified TRAIN polarity examples."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from raybev.config import CLASSES
from raybev.near24_metrics import _match, MATCH_METERS, SCORE_THRESHOLD
from raybev.yolo26 import sha256


def read_shards(folder, split):
    records, headers = [], []
    for path in sorted(folder.glob(f'{split}-*.jsonl')):
        with path.open() as stream:
            headers.append(json.loads(next(stream)))
            records.extend(json.loads(line) for line in stream)
    if not headers:
        raise ValueError(f'No completed {split} shards')
    sizes = ('split', 'checkpoint_sha256', 'annotation_sha256', 'total_frames', 'shards')
    if split == 'train':
        sizes += ('verified_sha256',)
    meta = {key: headers[0][key] for key in sizes}
    if (meta['split'] != split or any(any(h[k] != meta[k] for k in sizes) for h in headers)
            or sorted(h['shard'] for h in headers) != list(range(meta['shards']))
            or len(records) != meta['total_frames'] or len({row['token'] for row in records}) != len(records)):
        raise ValueError(f'Incomplete or mixed {split} audit')
    return meta, records


def validation_report(rows):
    failures = []
    forward_matches = 0
    heavy = {
        name: dict(labels=0, matched_class=0, tracks=set(), any_class_50cm_score10=0,
                   any_class_50cm_score01=0, any_class_1m_score10=0, nearest_class=Counter())
        for name in ('truck', 'van', 'bus')
    }
    for row in rows:
        ps = np.asarray(row['predictions'], dtype=np.float32).reshape(-1, 10)
        gs = np.asarray(row['truth'], dtype=np.float32).reshape(-1, 8)
        pairs = _match(ps, gs, class_aware=True)
        if pairs != dict(row['matches']):
            raise ValueError('Stored match differs from the validation protocol')
        for d, g in pairs.items():
            truth = gs[g]
            if int(truth[7]) != 0 or math.cos(truth[6]) < math.sqrt(.5):
                continue
            forward_matches += 1
            if math.cos(ps[d, 6]) > 0:
                continue
            margin, axis = row['margin'][g], row['axis_deg'][g]
            wrong_front, wrong_axis = margin <= 0., axis > 30.
            category = ('both' if wrong_axis else 'front_sign_only') if wrong_front else (
                'axis_only' if wrong_axis else 'both_correct_at_labeled_center')
            failure = dict(token=row['token'], track=row['tracks'][g], category=category,
                           range_m=float(np.linalg.norm(truth[:2])), center_error_m=float(
                               np.linalg.norm(ps[d, :2] - truth[:2])), axis_error_deg=axis, front_margin=margin,
                           gt_cell_collision=row['cells'].count(row['cells'][g]) > 1,
                           wrong_polarity_at_labeled_center=math.cos(row['gt_yaw'][g]) <= 0.)
            failures.append(failure)
        matched = set(pairs.values())
        for g, box in enumerate(gs):
            name = CLASSES[int(box[7])]
            if name not in heavy:
                continue
            stats = heavy[name]
            stats['labels'] += 1
            stats['matched_class'] += g in matched
            if row['tracks'][g] is not None:
                stats['tracks'].add(tuple(row['tracks'][g]))
            distances = np.linalg.norm(ps[:, :2] - box[:2], axis=1)
            accepted = ps[:, 8] >= SCORE_THRESHOLD
            stats['any_class_50cm_score10'] += bool(((distances <= MATCH_METERS) & accepted).any())
            stats['any_class_50cm_score01'] += bool((distances <= MATCH_METERS).any())
            stats['any_class_1m_score10'] += bool(((distances <= 1.) & accepted).any())
            nearby = np.flatnonzero((distances <= MATCH_METERS) & accepted)
            if len(nearby):
                closest = nearby[distances[nearby].argmin()]
                stats['nearest_class'][CLASSES[int(ps[closest, 7])]] += 1
    for stats in heavy.values():
        stats['tracks'] = len(stats['tracks'])
    return dict(forward_matches=forward_matches, wrong_forward=len(failures),
                failure_types=Counter(row['category'] for row in failures),
                wrong_polarity_at_labeled_center=sum(row['wrong_polarity_at_labeled_center'] for row in failures),
                distinct_failure_tracks=len({tuple(row['track']) for row in failures if row['track'] is not None}),
                failures_by_track=Counter('/'.join(row['track']) for row in failures if row['track'] is not None),
                cell_collisions=sum(row['gt_cell_collision'] for row in failures), heavy=heavy, failures=failures)


def hard_targets(rows):
    tracks = defaultdict(list)
    candidates = Counter()
    for row in rows:
        for sample in row['hard_candidates']:
            candidates['verified_forward'] += 1
            if not sample['cell_unique'] or sample['track'] is None or sample['axis_deg'] > 30:
                continue
            margin = sample['margin']
            if margin > .25:
                continue
            candidates['wrong_sign' if margin <= 0 else 'weak_sign'] += 1
            # The weight is higher for incorrect signs, and capped per track.
            weight = min(sample['weight'], 1.5) / 1.5 * (1. if margin <= 0 else .5)
            key = tuple(sample['track'])
            tracks[key].append(dict(token=row['token'], raw_index=sample['index'],
                                    yaw=sample['yaw'], weight=weight, margin=margin, axis_deg=sample['axis_deg']))
    targets = []
    for group in tracks.values():
        scale = max(1., sum(sample['weight'] for sample in group) / 2.)
        for sample in group:
            sample['weight'] /= scale
            targets.append(sample)
    if not targets:
        raise ValueError('No eligible verified hard TRAIN centers')
    return targets, dict(candidates, tracks=len(tracks), weight_mass=sum(row['weight'] for row in targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('audit', 'report'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--targets', type=Path)
    parser.add_argument('--verified', type=Path)
    parser.add_argument('--lidar-audit', type=Path)
    args = parser.parse_args()
    if bool(args.targets) != bool(args.verified):
        parser.error('Supply both --targets and --verified to mine TRAIN')
    meta, rows = read_shards(args.audit, 'val')
    result = dict(meta, **validation_report(rows))
    if args.lidar_audit:
        lidar = json.loads(args.lidar_audit.read_text())['splits']['val']
        if lidar['annotations_sha256'] != meta['annotation_sha256']:
            raise ValueError('LiDAR audit must use the same VAL labels')
        result['heavy_lidar'] = lidar['heavy_classes']
    if args.targets:
        train, examples = read_shards(args.audit, 'train')
        if (train['checkpoint_sha256'] != meta['checkpoint_sha256'] or
                train['annotation_sha256'] == meta['annotation_sha256'] or
                train['verified_sha256'] != sha256(args.verified)):
            raise ValueError('Require disjoint TRAIN and VAL audits from the same seed')
        targets, stats = hard_targets(examples)
        result['train_mining'] = stats
        manifest = dict(version='near24_hard_heading_v1', checkpoint_sha256=train['checkpoint_sha256'],
                        train_annotations_sha256=train['annotation_sha256'], verified_sha256=sha256(args.verified),
                        targets=targets)
        with args.targets.open('x') as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write('\n')
    with args.report.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'failures'}, indent=2))


if __name__ == '__main__':
    main()
