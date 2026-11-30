#!/usr/bin/env python3
"""Cache frame predictions and physical poses for causal postprocessing replay."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from render_near24_projected import bag_frames, bag_poses, read_images, validation_frames, validation_poses
from raybev.near24 import decode_near24, load_checkpoint
from raybev.yolo26 import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--val-ann', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.output.exists():
        parser.error('Choose a valid shard and new output')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    source = args.checkpoint.parent / 'source_calibration.json'
    canonical = args.checkpoint.parent / 'canonical_calibration.json'
    model, state = load_checkpoint(args.checkpoint, canonical)
    if args.val_ann:
        frames, cameras, maps, transform = validation_frames(args, model, state, source, canonical)
        poses = validation_poses(args.val_ann, transform)
    else:
        frames, cameras, maps, _ = bag_frames(args, model, canonical)
        poses = bag_poses(args.root, frames)
    indices = np.array_split(np.arange(len(frames)), args.shards)[args.shard]
    partial = args.output.with_suffix('.partial')
    with partial.open('x') as output, torch.inference_mode():
        output.write(json.dumps(dict(checkpoint_sha256=sha256(args.checkpoint), checkpoint_epoch=state['epoch'],
                                     total_frames=len(frames), score_floor=.01)) + '\n')
        for count, index in enumerate(indices, 1):
            frame = frames[index]
            _, inputs = read_images(frame.images, cameras, maps, model.cfg)
            boxes = decode_near24(model(inputs), model.cfg)[0].numpy()
            row = dict(poses[index], frame=int(index), truth=frame.truth.tolist(), predictions=boxes.tolist())
            output.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
            if count % 25 == 0 or count == len(indices):
                print(f'{count}/{len(indices)}', flush=True)
    partial.replace(args.output)


if __name__ == '__main__':
    main()
