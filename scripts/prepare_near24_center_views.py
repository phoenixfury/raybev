#!/usr/bin/env python3
"""Build a TRAIN-only nearby-cell eligibility list from audited LiDAR tracks."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.rosa_dataset import load_annotations
from raybev.yolo26 import sha256


def corroborated_rows(rows):
    sizes = np.array([row['box_baselink'][3:5] for row in rows])
    if len(rows) < 4 or (np.ptp(sizes, axis=0) > [.40, .22]).any():
        return []
    yaws = np.array([row['world_yaw'] for row in rows])
    axis = .5 * math.atan2(np.sin(2 * yaws).mean(), np.cos(2 * yaws).mean())
    polarity = np.cos(yaws - axis)
    if (abs(polarity) < math.cos(math.radians(25))).any():
        return []
    votes = defaultdict(list)
    for row, alignment in zip(rows, polarity):
        lidar = row['lidar']
        face = lidar['face']
        if not face or face['returns'] < 16 or lidar['points_inside_above_road'] < 40:
            continue
        length, width = row['box_baselink'][3:5]
        side = face['side']
        extent = np.asarray(lidar['robust_crop_extent_local_m'])
        # Opposing end scans each need a wide lateral span near the two labeled edges.
        if max(abs(extent[0, 1] + width / 2), abs(extent[1, 1] - width / 2)) > .28:
            continue
        direction = side * (1 if alignment > 0 else -1)
        votes[direction].append((row, abs(face['x'] - side * length / 2)))
    for direction in (-1, 1):
        group = votes[direction]
        if len({row['time_ns'] for row, _ in group}) < 2:
            return []
        errors = [error for _, error in group]
        if np.median(errors) > .20 or np.quantile(errors, .75) > .30:
            return []
    return [row for group in votes.values() for row, error in group if error <= .30]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence
    revised = root / 'revised/fisheye3dod_infos_train.pkl'
    revision = json.loads((root / 'revised/revision.json').read_text())
    audit = root / 'audit/audit.json'
    if (sha256(revised) != revision['train_annotations_sha256'] or
            sha256(audit) != revision['audit_sha256']):
        raise ValueError('Evidence does not match the reviewed annotation revision')
    annotations = {str(row['token']): row for row in load_annotations(revised)['data_list']}
    edits = json.loads((root / 'revised/applied_edits.json').read_text())
    reviewed = {(str(edit['token']), edit['index']): edit for edit in edits if edit['edit'] == 'geometry'}
    evidence = root / 'audit/train_heavy_lidar.jsonl'
    groups = defaultdict(list)
    with evidence.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row['token']), row['index']
            ann = annotations[key[0]]
            if (ann['metainfo']['temporal_split'] != 'train' or
                    str(ann['metainfo']['sequence_id']) != row['sequence'] or
                    str(ann['annos']['gt_ids'][key[1]]) != row['track'] or
                    str(ann['annos']['gt_names'][key[1]]).lower() != row['class_name']):
                raise ValueError(f'Audited box identity differs from revised TRAIN for {key}')
            groups[row['sequence'], row['track'], row['class_name']].append(row)
    selected = []
    for group in groups.values():
        manual = [row for row in group if (str(row['token']), row['index']) in reviewed]
        for row in manual or corroborated_rows(group):
            key = str(row['token']), row['index']
            if manual:
                new_box = annotations[key[0]]['annos']['gt_boxes'][key[1]]
                if not np.allclose(new_box[:6], reviewed[key]['after'][:6], rtol=0., atol=1.e-6):
                    raise ValueError(f'Reviewed edit differs from revised TRAIN for {key}')
            selected.append({field: row[field] for field in ('token', 'index', 'sequence', 'track', 'class_name')})
            selected[-1]['evidence'] = 'reviewed_geometry' if manual else 'opposing_lidar_scans'
            selected[-1]['original_range_m'] = math.hypot(*row['box_baselink'][:2])
    if sum(row['evidence'] == 'reviewed_geometry' for row in selected) != len(reviewed):
        raise ValueError('Some reviewed geometry rows were absent from the audit')
    document = dict(version='near24_center_views_v1', train_annotations_sha256=sha256(revised),
                    source_calibration_sha256=revision['source_calibration_sha256'],
                    lidar_evidence_sha256=sha256(evidence), boxes=selected)
    with args.output.open('x') as stream:
        json.dump(document, stream, indent=2)
        stream.write('\n')
    counts = Counter((row['class_name'], row['evidence']) for row in selected)
    print(counts)


if __name__ == '__main__':
    main()
