#!/usr/bin/env python3
"""Apply reviewed LiDAR length and facing corrections to a new TRAIN file."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from raybev.near24_training import REVISION_VERSION
from raybev.detection import in_bev_range
from raybev.near24 import Near24Config
from raybev.rosa_dataset import boxes_to_baselink, load_annotations, read_T_base_clidar
from raybev.yolo26 import sha256


def box_key(row):
    return str(row['token']), int(row['index'])


def track_key(row):
    return row['sequence'], row['track'], row['class_name']


def select_approvals(approval, candidates, key, purpose):
    by_key = {key(item): item for item in candidates}
    selected = {}
    for entry in approval:
        identity = key(entry)
        if identity not in by_key or identity in selected or not entry.get('reason', '').strip():
            raise ValueError(f'Require one explained {purpose} review for a known candidate: {identity}')
        selected[identity] = (entry, by_key[identity])
    return selected


def geometry_edit(raw, current_pose, measurement, review):
    old = raw[:7].copy()
    raw[3] = measurement['fitted_length_m']
    if review.get('apply_center_shift', False):
        direction = np.array([math.cos(raw[6]), math.sin(raw[6]), 0.])
        projected = np.asarray(current_pose)[:3, :3] @ direction
        world_yaw = math.atan2(projected[1], projected[0])
        sign = 1 if math.cos(world_yaw - measurement['reference_world_axis_rad']) > 0 else -1
        raw[:3] += direction * (sign * measurement['longitudinal_shift_m'])
    return old.tolist()


def build_revision(annotation, audit, approvals, transform):
    lengths = select_approvals(approvals.get('length_approvals', []), audit['length_review'],
                               track_key, 'length')
    facing = select_approvals(approvals.get('facing_flips', []), audit['facing_review'],
                              box_key, 'facing')
    kept = select_approvals(approvals.get('facing_keep', []), audit['facing_review'], box_key, 'facing')
    if set(kept).intersection(facing):
        raise ValueError('A facing label cannot be kept and flipped')
    masks = {box_key(entry): entry for entry in audit['facing_review']}
    cfg = Near24Config()
    result = []
    length_changes = Counter()
    matched_facing = set()
    for row in annotation['data_list']:
        token = str(row['token'])
        meta = row['metainfo']
        if meta.get('temporal_split') != 'train':
            raise ValueError('Label revision accepts TRAIN rows only')
        ann = row['annos']
        boxes = np.asarray(ann['gt_boxes'])
        known = ~np.asarray(ann.get('gt_ignore', np.zeros(len(boxes), bool)), dtype=bool)
        for index in np.flatnonzero(known):
            identity = (token, int(index))
            name = str(ann['gt_names'][index]).lower()
            track = (str(meta['sequence_id']), str(ann['gt_ids'][index]), name)
            if track in lengths:
                review, measurement = lengths[track]
                old = geometry_edit(boxes[index], meta['T_world_CLIDAR'], measurement, review)
                new_base = boxes_to_baselink(boxes[index:index + 1], 'CLIDAR', transform)
                if not in_bev_range(new_base, cfg).all():
                    raise ValueError(f'Label edit would cross the 24 m boundary in frame {token}')
                length_changes[track] += 1
                result.append(dict(token=token, index=int(index), class_name=name, track=track[1],
                                   edit='geometry', before=old, after=boxes[index, :7].tolist(),
                                   reason=review['reason']))
            if identity not in masks:
                continue
            evidence = masks[identity]
            if (name != evidence['class_name'] or track[0] != evidence['sequence'] or
                    track[1] != evidence['track']):
                raise ValueError(f'Facing review points to a different object in frame {token}')
            matched_facing.add(identity)
            if identity in kept:
                continue
            elif identity in facing:
                review, _ = facing[identity]
                yaw = float(boxes[index, 6])
                boxes[index, 6] = math.atan2(-math.sin(yaw), -math.cos(yaw))
                result.append(dict(token=token, index=int(index), class_name=name, track=track[1],
                                   edit='facing_flip', before=yaw, after=float(boxes[index, 6]), reason=review['reason']))
            else:
                if 'gt_facing_weight' not in ann:
                    ann['gt_facing_weight'] = np.ones(len(boxes), dtype=np.float32)
                ann['gt_facing_weight'][index] = 0.
                result.append(dict(token=token, index=int(index), class_name=name, track=track[1],
                                   edit='facing_mask', reason=evidence['reason']))
    if matched_facing != set(masks) or set(length_changes) != set(lengths):
        raise ValueError('The audited review does not align with all of its TRAIN objects')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('train-ann', 'val-ann', 'calibration', 'audit', 'review', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new directory for the revised TRAIN file')
    audit = json.loads(args.audit.read_text())
    review = json.loads(args.review.read_text())
    train_hash, val_hash, audit_hash = (sha256(path) for path in (args.train_ann, args.val_ann, args.audit))
    if (audit.get('version') != 'near24_lidar_audit_v1' or review.get('audit_sha256') != audit_hash or
            train_hash != audit['splits']['train']['annotations_sha256'] or
            val_hash != audit['splits']['val']['annotations_sha256']):
        raise ValueError('Review, audit, TRAIN and VAL need matching provenance')
    document = load_annotations(args.train_ann)
    prepared = document['near24_annotations']
    if (prepared['source_calibration_sha256'] != audit['calibration_sha256'] or
            sha256(args.calibration) != audit['calibration_sha256'] or prepared['center_radius_m'] != 24.):
        raise ValueError('The review requires the original near24 calibration and radius')
    if any('gt_facing_weight' in row['annos'] for row in document['data_list']):
        raise ValueError('Apply this review to the original prepared annotations')
    edits = build_revision(document, audit, review, read_T_base_clidar(args.calibration))
    if not edits:
        raise ValueError('The review produces no revised supervision')
    document['near24_lidar_revision'] = dict(version=REVISION_VERSION, audit_sha256=audit_hash,
                                             review_sha256=sha256(args.review))
    args.output.mkdir(parents=True)
    path = args.output / 'fisheye3dod_infos_train.pkl'
    with path.open('wb') as stream:
        pickle.dump(document, stream, protocol=4)
    counts = Counter((item['class_name'], item['edit']) for item in edits)
    manifest = dict(version=REVISION_VERSION, source_train_annotations_sha256=train_hash,
                    train_annotations_sha256=sha256(path), val_annotations_sha256=val_hash,
                    source_calibration_sha256=audit['calibration_sha256'], audit_sha256=audit_hash,
                    review_sha256=sha256(args.review), edits=[
                        dict(class_name=name, edit=change, boxes=count)
                        for (name, change), count in sorted(counts.items())])
    (args.output / 'revision.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    (args.output / 'applied_edits.json').write_text(json.dumps(edits, indent=2, allow_nan=False) + '\n')
    print(json.dumps(manifest['edits'], indent=2))


if __name__ == '__main__':
    main()
