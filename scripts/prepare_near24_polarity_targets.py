#!/usr/bin/env python3
"""Bind appearance-corroborated polarity labels to a near24 TRAIN manifest."""
import argparse
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.geometry import load_cameras, project_fisheye
from raybev.near24 import Near24Config
from raybev.near24_metrics import track_keys
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


def camera_views(checkpoint, cfg, cap, appearance, dataset, truth, frames, trusted):
    """Project unsigned landmarks into the training input for per-camera supervision."""
    canonical = checkpoint.parent / 'canonical_calibration.json'
    lookup = np.full(len(truth), -1, dtype=int)
    lookup[cap['gt_index']] = np.arange(len(cap['gt_index']))
    objects = appearance['index']
    vectors = cap['gt_axis'][lookup[objects]]
    axes = .5 * np.arctan2(vectors[:, 0], vectors[:, 1])
    labels = (np.where(appearance['gt_sign'][:, None], 1., -1.) * appearance['orient']) > 0
    logits = np.clip(appearance['logits'], -12, 12)
    confirms = ((logits > 0) == labels) & (np.abs(logits) >= .55)
    weights = appearance['weight'] * confirms
    probability = .75 / (1. + np.exp(-logits / 1.5)) + .25 * labels
    landmarks = np.asarray([[-.39, -.26], [-.39, .26], [0., 0.], [.39, -.26], [.39, .26]])
    valid_object = np.zeros(len(truth), dtype=bool)
    valid_object[trusted] = True
    rows = []
    for i, cam in enumerate(load_cameras(canonical)):
        select = np.flatnonzero((appearance['camera'] == i) & valid_object[objects] & (weights.max(1) > .06))
        boxes = truth[objects[select]]
        axis = axes[select]
        along = np.column_stack((np.cos(axis), np.sin(axis)))
        points = np.repeat(boxes[:, None, :3], len(landmarks), axis=1)
        points[:, :, :2] += along[:, None] * boxes[:, None, 3:4] * landmarks[None, :, :1]
        points[:, :, 2] += boxes[:, None, 5] * landmarks[None, :, 1]
        uv, visible, _ = project_fisheye(points.reshape(-1, 3), cam)
        grid = (uv + 4 - cfg.feature_pixel_origin) * 2 / [cfg.image_width, cfg.image_height] - 1
        for j, coordinates, good in zip(select, grid.reshape(-1, 5, 2), visible.reshape(-1, 5).all(1)):
            if not good:
                continue
            token = str(dataset.rows[int(frames[objects[j]])]['token'])
            rows.append(dict(token=token, camera=i, grid=coordinates.tolist(), probability=probability[j].tolist(),
                             weight=weights[j].tolist()))
    return rows


def prepare(args):
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    provenance = state['provenance']
    source = args.checkpoint.parent / 'source_calibration.json'
    if (sha256(args.train_ann) != provenance['train_annotations_sha256'] or
            sha256(source) != provenance['source_calibration_sha256']):
        raise ValueError('TRAIN labels and camera calibration must match the checkpoint')
    cfg = Near24Config(**state['config'])
    ds = RosaCombinedDataset(args.root, args.train_ann.resolve(), cfg=cfg,
                             calibration=source)
    truth = np.concatenate([boxes.numpy() for boxes in ds.boxes])
    frames = np.repeat(np.arange(len(ds)), [len(boxes) for boxes in ds.boxes])
    tracks = [key for row in track_keys(ds) for key in row]
    mapping = np.concatenate(ds.box_source_indices)
    checkpoint_hash = sha256(args.checkpoint)
    with np.load(args.capture) as cap, np.load(args.votes) as appearance:
        if str(cap['checkpoint_sha256']) != checkpoint_hash or not np.array_equal(cap['truth'], truth):
            raise ValueError('TRAIN capture must match the reference checkpoint and annotations')
        idx = appearance['index']
        valid = np.zeros(len(truth), dtype=bool)
        valid[cap['gt_index']] = True
        if not valid[idx].all() or not (truth[idx, 7] == 0).all():
            raise ValueError('Visual votes must refer to captured TRAIN car annotations')
        weight = appearance['weight']
        confidence = np.bincount(idx, weights=weight.max(1), minlength=len(truth))
        vote = appearance['logits'] * appearance['orient'] * weight
        signed = np.where(appearance['gt_sign'], 1, -1)
        margin = (np.bincount(idx, weights=vote.sum(1)*signed, minlength=len(truth)) /
                  np.bincount(idx, weights=weight.sum(1), minlength=len(truth)).clip(1e-6))
        keep = np.flatnonzero((confidence > .12) & (margin >= 1.) &
                              (cap['facing_weight'] > 0) & (cap['motion'] >= 0))
        views = camera_views(args.checkpoint, cfg, cap, appearance, ds, truth, frames, keep)
    cos = np.cos(truth[keep, 6])
    direction = np.where(cos >= 2**-.5, 1, np.where(cos <= -2**-.5, -1, 0))
    counts = Counter(zip((tracks[i] for i in keep), direction.tolist()))
    quality = np.array([counts[tracks[i], int(d)]**-.65 for i,d in zip(keep,direction)])
    quality *= np.minimum(1., margin[keep]/2)
    quality /= quality.mean()
    targets = []
    for i, weight, sign in zip(keep, quality, direction):
        row = ds.rows[frames[i]]
        if row['metainfo']['temporal_split'] != 'train' or tracks[i] is None:
            raise ValueError('Use TRAIN targets with known tracks')
        targets.append(dict(token=str(row['token']), raw_index=int(mapping[i]),
                            yaw=float(truth[i,6]), direction=int(sign), weight=float(weight)))
    result = dict(version='near24_polarity_v1', source_checkpoint_sha256=checkpoint_hash,
                  train_annotations_sha256=provenance['train_annotations_sha256'],
                  source_calibration_sha256=provenance['source_calibration_sha256'],
                  canonical_calibration_sha256=provenance['canonical_calibration_sha256'],
                  appearance_votes_sha256=sha256(args.votes), targets=targets, camera_views=views)
    for key, name in ((1, 'forward'), (-1, 'backward'), (0, 'oblique')):
        mask = direction == key
        print(name, 'targets', int(mask.sum()), 'tracks', len({tracks[k] for k in keep[mask]}))
    if not ((direction == 1).any() and (direction == -1).any()):
        raise ValueError('The manifest requires both longitudinal polarities')
    print('Camera cues', len(views))
    with args.output.open('x') as f:
        json.dump(result, f, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'root', 'train-ann', 'capture', 'votes', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    prepare(parser.parse_args())
