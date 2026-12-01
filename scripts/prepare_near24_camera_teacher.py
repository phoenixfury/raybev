#!/usr/bin/env python3
"""Cross-fit a frozen camera feature teacher on motion-corroborated TRAIN cars."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.near24 import Near24Config
from raybev.near24_heading_focus import close_side_mask, load_heading_evidence
from raybev.near24_metrics import track_keys
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'train-ann', 'seed-run', 'evidence', 'capture', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    seed = args.seed_run
    state = torch.load(seed / 'best_reliable.pt', weights_only=True, map_location='cpu')
    provenance = state['provenance']
    for field, path in (
        ('train_annotations_sha256', args.train_ann),
        ('source_calibration_sha256', seed / 'source_calibration.json'),
        ('canonical_calibration_sha256', seed / 'canonical_calibration.json'),
    ):
        if sha256(path) != provenance[field]:
            raise ValueError(f'Mismatched {field}')
    ds = RosaCombinedDataset(args.root, args.train_ann.resolve(), cfg=Near24Config(**state['config']),
                             calibration=seed / 'source_calibration.json')
    priority, _ = load_heading_evidence(args.evidence, ds, provenance)
    records, yaw, tracks, drives = [], [], [], []
    for row, boxes, indices, keys in zip(ds.rows, ds.boxes, ds.box_source_indices, track_keys(ds)):
        token = str(row['token'])
        if token not in priority:
            continue
        boxes = boxes.numpy()
        eligible = close_side_mask(boxes) & (boxes[:, 7] == 0) & (np.asarray(priority[token][:len(boxes)]) == 1)
        for i in np.flatnonzero(eligible):
            records.append({'token': token, 'raw_index': int(indices[i])})
            yaw.append(float(boxes[i, 6]))
            tracks.append(str(keys[i]))
            drives.append(str(row['metainfo']['sequence_id']))
    yaw, tracks, drives = map(np.asarray, (yaw, tracks, drives))
    with np.load(args.capture) as cap:
        if not np.allclose(cap['target'], yaw, atol=1e-6) or not np.array_equal(cap['track'], tracks):
            raise ValueError('The camera capture does not align with the current TRAIN labels')
        # The capture ends with four camera visibility indicators and XY.
        # Visibility-masked feature values are kept, explicit geometry omitted.
        features = cap['camera_center'][:, :-6].astype(np.float64)
    y = np.column_stack((np.sin(2*yaw), np.cos(2*yaw), np.sin(yaw), np.cos(yaw)))
    teacher = np.empty_like(y)
    for drive in np.unique(drives):
        holdout = drives == drive
        train = features[~holdout]
        _, track_index, track_count = np.unique(tracks[~holdout], return_inverse=True, return_counts=True)
        weights = 1 / track_count[track_index]
        weights /= weights.sum()
        scale = train.std(axis=0).clip(.05)
        x = (train - weights @ train) / scale
        mean_y = weights @ y[~holdout]
        coef = np.linalg.solve((x.T * weights) @ x + .1 * np.eye(x.shape[1]), (x.T * weights) @ (y[~holdout] - mean_y))
        teacher[holdout] = (features[holdout] - weights @ train) / scale @ coef + mean_y
    retained = []
    for record, proposal, label in zip(records, teacher, y):
        axis_norm, front_norm = (np.linalg.norm(proposal[:2]), np.linalg.norm(proposal[2:]))
        if min(axis_norm, front_norm) < .15:
            continue
        axis_alignment = (proposal[:2] @ label[:2]) / axis_norm
        front_alignment = (proposal[2:] @ label[2:]) / front_norm
        if axis_alignment < .5 or front_alignment < .5:
            continue
        # Keep the two regressions separate. Preserve teacher magnitude as a
        # measure of ambiguity and damp extrapolated vectors at unit norm.
        record['axis'] = (proposal[:2] / max(1., axis_norm)).tolist()
        record['front'] = (proposal[2:] / max(1., front_norm)).tolist()
        record['weight'] = float(min(axis_alignment, front_alignment))
        retained.append(record)
    document = {'version': 'near24_camera_teacher_v1',
                **{key: provenance[key] for key in ('train_annotations_sha256',
                   'source_calibration_sha256', 'canonical_calibration_sha256')},
                'source_checkpoint_sha256': sha256(seed / 'best_reliable.pt'),
                'feature_capture_sha256': sha256(args.capture),
                'heading_evidence_sha256': sha256(args.evidence),
                'train_labels': len(records), 'train_drives': len(set(drives)), 'targets': retained}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    print(f'Cross-fit {len(records)} labels over {len(set(drives))} TRAIN drives, retained {len(retained)} teacher targets')


if __name__ == '__main__':
    main()
