#!/usr/bin/env python3
"""Measure seed heading at labeled cells and mine hard verified TRAIN centers."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from raybev.detection import decode_heading, metric_to_cell
from raybev.near24 import decode_near24, load_checkpoint
from raybev.near24_metrics import _match, track_keys
from raybev.near24_polarity import load_polarity_targets
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


def headings(outputs, boxes, cfg):
    row, col = metric_to_cell(boxes[:, 0], boxes[:, 1], cfg)
    cells = torch.stack((row, col), dim=1).add(.5).floor().long().clamp_(0, cfg.bev_height - 1)
    r, c = cells.unbind(1)
    axis = outputs[4][0, :, r, c].T.float()
    vector = outputs[6][0, :, r, c].T.float()
    yaw = boxes[:, 6]
    target = torch.stack((yaw.sin(), yaw.cos()), dim=1)
    axis_yaw = .5 * torch.atan2(axis[:, 0], axis[:, 1])
    directed, _ = decode_heading(axis, vector, cfg)
    axis_error = (axis_yaw - yaw).cos().abs().clamp(0, 1).acos().rad2deg()
    margin = (vector * target).sum(1)
    return axis_error.tolist(), margin.tolist(), directed.tolist(), cells.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('checkpoint', 'root', 'ann', 'source', 'canonical', 'output'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--verified', type=Path, help='Mine TRAIN only from this verified manifest')
    parser.add_argument('--evidence-reference', help='Pinned reference SHA used to create verified evidence')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if args.output.exists() or not 0 <= args.shard < args.shards:
        parser.error('Choose a new output and a valid shard')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model, state = load_checkpoint(args.checkpoint, args.canonical)
    cfg = model.cfg
    provenance = state['provenance']
    split = 'train' if args.verified else 'val'
    if sha256(args.ann) != provenance[f'{split}_annotations_sha256'] or sha256(args.source) != provenance['source_calibration_sha256']:
        raise ValueError('Audit requires the seed annotations and camera calibration')
    ds = RosaCombinedDataset(args.root, args.ann.resolve(), calibration=args.source,
                             canonical_calibration=args.canonical, cfg=cfg, strict_size=False)
    if any(row['metainfo']['temporal_split'] != split for row in ds.rows):
        raise ValueError('Unexpected split in audit annotations')
    verified = (load_polarity_targets(args.verified, ds, provenance, args.evidence_reference, normalize=False)
                if args.verified else None)
    indices = [i for i, row in enumerate(ds.rows) if verified is None or
               any(sign == 1 for _, sign in verified.get(str(row['token']), {}).values())]
    tracks = track_keys(ds)
    shard = np.array_split(indices, args.shards)[args.shard]
    partial = args.output.with_suffix('.partial')
    with partial.open('x') as file, torch.inference_mode():
        meta = dict(split=split, checkpoint_sha256=sha256(args.checkpoint), annotation_sha256=sha256(args.ann),
                    total_frames=len(indices), shard=args.shard, shards=args.shards)
        if args.verified:
            meta['verified_sha256'] = sha256(args.verified)
        file.write(json.dumps(meta) + '\n')
        for count, i in enumerate(shard, 1):
            image, _, token = ds[int(i)]
            gt = ds.boxes[i]
            outputs = model(image[None])
            axis, margins, yaw, cells = headings(outputs, gt, cfg)
            if verified is not None:
                rows = [dict(index=int(ds.box_source_indices[i][j]), yaw=float(gt[j, 6]),
                             weight=w, axis_deg=axis[j], margin=margins[j], track=tracks[i][j],
                             x=float(gt[j, 0]), y=float(gt[j, 1]),
                             cell_unique=cells.count(cells[j]) == 1)
                        for j, (w, sign) in verified[token].items() if sign == 1]
                row = dict(token=token, hard_candidates=rows)
            else:
                pred = decode_near24(outputs, cfg)[0].numpy()
                matches = _match(pred, gt.numpy(), class_aware=True)
                row = dict(token=token, tracks=tracks[i], truth=gt.tolist(), predictions=pred.tolist(),
                           matches=[(int(d), int(g)) for d, g in matches.items()], axis_deg=axis, margin=margins, gt_yaw=yaw,
                           cells=cells)
            file.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            if count % 25 == 0 or count == len(shard):
                print(f'{count}/{len(shard)}', flush=True)
    partial.replace(args.output)


if __name__ == '__main__':
    main()
