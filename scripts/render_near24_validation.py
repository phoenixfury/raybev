#!/usr/bin/env python3
"""Render four camera views and labeled/predicted BEV boxes."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.config import CLASSES
from raybev.near24 import RGB_MEAN, RGB_STD, decode_near24, load_checkpoint
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'root', 'val-ann', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    source = args.checkpoint.parent / 'source_calibration.json'
    canonical = args.checkpoint.parent / 'canonical_calibration.json'
    model, state = load_checkpoint(args.checkpoint, canonical)
    for path, key in ((source, 'source_calibration_sha256'), (args.val_ann, 'val_annotations_sha256')):
        if sha256(path) != state['provenance'][key]:
            raise ValueError(f'Checkpoint provenance differs for {path}')
    dataset = RosaCombinedDataset(args.root, args.val_ann.resolve(), calibration=source,
                                  canonical_calibration=canonical, cfg=model.cfg)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), 6, (1200, 520))
    if not writer.isOpened():
        raise OSError(args.output)
    mean = torch.tensor(RGB_MEAN)[None, :, None, None]
    std = torch.tensor(RGB_STD)[None, :, None, None]

    def pixel(xy):
        return np.rint(np.array([960, 267]) - np.asarray(xy)[..., ::-1] * 9.2).astype(np.int32)

    def draw(canvas, box, color, label):
        c, s = np.cos(box[6]), np.sin(box[6])
        local = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * box[3:5] / 2
        outline = local @ np.array([[c, s], [-s, c]]) + box[:2]
        cv2.polylines(canvas, [pixel(outline)], True, color, 1, cv2.LINE_AA)
        origin = tuple(pixel(box[:2]))
        cv2.arrowedLine(canvas, origin, tuple(pixel(box[:2] + np.array([c, s]) * box[3]/2)),
                        color, 1, cv2.LINE_AA, tipLength=.25)
        if label:
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)

    try:
        with torch.inference_mode():
            for index in range(len(dataset)):
                imgs, truth, token = dataset[index]
                preds = decode_near24(model(imgs.unsqueeze(0)), model.cfg, score_floor=.10)[0].numpy()
                canvas = np.full((520, 1200, 3), 20, np.uint8)
                cameras = ((imgs * std + mean).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).numpy()
                for i, (camera, name) in enumerate(zip(cameras, ('Front', 'Rear', 'Left', 'Right'))):
                    y, x = divmod(i, 2)
                    tile = cv2.resize(camera[..., ::-1], (360, 240))
                    cv2.putText(tile, name, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
                    canvas[40+y*240:280+y*240, x*360:(x+1)*360] = tile
                for radius in (8, 16, 20, 24):
                    cv2.circle(canvas, (960, 267), round(radius * 9.2), (65, 65, 65), 1)
                for box in truth.numpy():
                    draw(canvas, box, (145, 145, 145), '')
                for box in preds:
                    draw(canvas, box, (55, 225, 255), f'{CLASSES[int(box[7])]} {box[8]:.2f}')
                cv2.putText(canvas, f'Diverse epoch {state["epoch"]} | {index+1}/{len(dataset)} | {token}',
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .58, (240, 240, 240), 1)
                cv2.putText(canvas, 'Gray: labels   Yellow: predictions >= 0.10   Up: forward',
                            (732, 25), cv2.FONT_HERSHEY_SIMPLEX, .47, (240, 240, 240), 1)
                writer.write(canvas)
                if (index + 1) % 100 == 0:
                    print(f'{index+1}/{len(dataset)}', flush=True)
    finally:
        writer.release()


if __name__ == '__main__':
    main()
