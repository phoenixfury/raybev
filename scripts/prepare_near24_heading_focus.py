#!/usr/bin/env python3
"""Build front/rear supervision from TRAIN tracks with stable world motion."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_near24_lidar import fit_motion, world_record
from raybev.geometry import load_cameras, project_fisheye
from raybev.near24 import Near24Config
from raybev.near24_metrics import track_keys
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


def side_support(box, cameras):
    camera = cameras[2 if box[1] >= 0 else 3]
    _, valid, theta = project_fisheye(box[None, :3], camera)
    return camera.name if valid[0] and theta[0] <= np.deg2rad(95.) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'train-ann', 'source-calibration', 'canonical-calibration', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    data = RosaCombinedDataset(args.root, args.train_ann.resolve(), calibration=args.source_calibration,
                               cfg=Near24Config())
    cameras = load_cameras(args.canonical_calibration)
    groups = defaultdict(list)
    for row, boxes, indices, keys in zip(data.rows, data.boxes, data.box_source_indices, track_keys(data)):
        if row['metainfo']['temporal_split'] != 'train':
            raise ValueError('Motion evidence must come from the TRAIN split')
        if row['metainfo'].get('T_world_CLIDAR') is None:
            continue
        weights = row['annos'].get('gt_facing_weight', np.ones(len(row['annos']['gt_boxes'])))
        for box, index, key in zip(boxes.numpy(), indices, keys):
            if key is None or int(box[7]) not in (0, 3, 4, 5):
                continue
            record = world_record(row, index, box, key)
            record['label_weight'] = float(weights[index])
            record['side_camera'] = side_support(box, cameras)
            groups[key + (record['class_name'],)].append(record)
    selected = []
    total = Counter()
    for rows in groups.values():
        rows.sort(key=lambda row: row['time_ns'])
        fit_motion(rows)
        for row in rows:
            evidence = row.get('motion')
            if not evidence:
                continue
            total['motion_supported'] += 1
            # Retain the labeled geometric axis and require independent track
            # motion to corroborate its front/rear sign.
            if not evidence['agrees'] or row['label_weight'] <= 0.:
                total['withheld_direction_conflict_or_mask'] += 1
                continue
            box = row['box_baselink']
            distance = float(np.hypot(box[0], box[1]))
            bearing = np.arctan2(box[1], box[0])
            aspect = abs(float(np.cos(bearing - box[6])))
            close_side = distance <= 12. and aspect <= np.cos(np.deg2rad(40.)) and row['side_camera']
            selected.append(dict(token=row['token'], index=row['index'], sequence=row['sequence'],
                                 track=row['track'], class_name=row['class_name'], range_m=distance,
                                 side_camera=row['side_camera'] if close_side else None,
                                 priority=1. if close_side else .35, motion=evidence))
    summary = {}
    for name in ('car', 'truck', 'van', 'bus'):
        group = [row for row in selected if row['class_name'] == name]
        side = [row for row in group if row['side_camera']]
        summary[name] = dict(corroborated_boxes=len(group), close_side_boxes=len(side),
                             close_side_tracks=len({(row['sequence'], row['track']) for row in side}))
    document = dict(version='near24_heading_focus_v1',
                    train_annotations_sha256=sha256(args.train_ann),
                    source_calibration_sha256=sha256(args.source_calibration),
                    canonical_calibration_sha256=sha256(args.canonical_calibration),
                    evidence_counts=dict(total), coverage=summary, boxes=selected)
    with args.output.open('x') as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(coverage=summary, audit=dict(total)), indent=2))


if __name__ == '__main__':
    main()
