#!/usr/bin/env python3
"""Materialize a 24 m BASELINK version of the reviewed ROSA TRAIN and VAL annotations."""

import argparse
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from raybev.config import CLASSES
from raybev.detection import in_bev_range
from raybev.near24 import Near24Config
from raybev.near24_metrics import footprint_mask
from raybev.rosa_dataset import load_annotations, parse_box_annotations, read_T_base_clidar
from raybev.yolo26 import sha256


def slice_objects(annos, indices, ignored):
    count = len(annos['gt_names'])
    new = {}
    for name, values in annos.items():
        if name == 'gt_ignore':
            continue
        if isinstance(values, (np.ndarray, list, tuple)) and np.ndim(values) and len(values) == count:
            new[name] = np.asarray(values)[indices]
        elif name.startswith('gt_'):
            raise ValueError(f'Nonaligned annotation field {name}')
        else:
            new[name] = values
    if ignored.any():
        new['gt_ignore'] = ignored
    return new


def prepare_split(path, split, transform, calibration_hash):
    annotation = load_annotations(path)
    if 'near24_annotations' in annotation:
        raise ValueError('Use the full reviewed annotation split as the source')
    cfg = Near24Config()
    counts = np.zeros((4, len(CLASSES)), dtype=np.int64)
    tokens = set()
    for frame in annotation['data_list']:
        token = str(frame['token'])
        if token in tokens or frame['metainfo'].get('temporal_split') != split:
            raise ValueError(f'Invalid {split} frame token or split: {token}')
        tokens.add(token)
        known, index = parse_box_annotations(frame, T_base_clidar=transform, return_indices=True)
        known = known.numpy()
        center = in_bev_range(known, cfg)
        footprint = footprint_mask(known, cfg.center_radius_m)
        overlaps_boundary = footprint & ~center
        beyond_square = np.abs(known[:, :2]).max(axis=1) > cfg.center_radius_m
        labels = known[:, 7].astype(int)
        masks = (center, footprint, footprint & beyond_square, overlaps_boundary)
        for row, mask in zip(counts, masks):
            row += np.bincount(labels[mask], minlength=len(CLASSES))
        keep = index[center]
        ignored = np.empty(0, dtype=np.int64)
        if split == 'train':
            prior, prior_idx = parse_box_annotations(frame, T_base_clidar=transform,
                                                     only_ignored=True, return_indices=True)
            ignored = np.concatenate((index[overlaps_boundary],
                                      prior_idx[footprint_mask(prior.numpy(), cfg.center_radius_m)]))
        retained = np.sort(np.concatenate((keep, ignored)))
        frame['annos'] = slice_objects(frame['annos'], retained, np.isin(retained, ignored))
    if not tokens:
        raise ValueError(f'Empty {split} split')
    fields = ('center_count', 'footprint_intersects', 'center_outside_square', 'out_of_radius_overlap')
    results = {name: {field: int(counts[row, cls]) for row, field in enumerate(fields)}
               for cls, name in enumerate(CLASSES)}
    metadata = dict(version='baselink_center_radius_v1', center_radius_m=cfg.center_radius_m,
                    source_sha256=sha256(path), source_calibration_sha256=calibration_hash,
                    split=split, frames=len(tokens), classes=results,
                    train_boundary_ignore=split == 'train')
    annotation['near24_annotations'] = metadata
    return annotation, metadata, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('train-ann', 'val-ann', 'source-calibration', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new annotation output directory')
    transform = read_T_base_clidar(args.source_calibration)
    calibration = sha256(args.source_calibration)
    train, train_report, train_tokens = prepare_split(args.train_ann, 'train', transform, calibration)
    val, val_report, val_tokens = prepare_split(args.val_ann, 'val', transform, calibration)
    if train_tokens & val_tokens:
        raise ValueError('TRAIN and VAL tokens overlap')
    args.output.mkdir(parents=True)
    for split, data, report in (('train', train, train_report), ('val', val, val_report)):
        path = args.output / f'fisheye3dod_infos_{split}.pkl'
        with path.open('wb') as stream:
            pickle.dump(data, stream, protocol=4)
        report = dict(report, output_sha256=sha256(path))
        (args.output / f'{split}_report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'{split}: {report["frames"]} frames, '
              f'{sum(row["center_count"] for row in report["classes"].values())} GT centers in 24 m')


if __name__ == '__main__':
    main()
