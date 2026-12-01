#!/usr/bin/env python3
"""Decode native TIDL output dumps and apply host-side rotated BEV NMS."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from raybev.config import CLASSES
from raybev.near24 import Near24Config, OUTPUT_CHANNELS, decode_near24


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--score', type=float, default=.10)
    args = parser.parse_args()
    if not 0 <= args.score <= 1 or args.output.exists():
        parser.error('Use a score in [0, 1] and a new output path')
    metadata = json.loads((args.export / 'export_report.json').read_text())
    package = json.loads((args.package / 'manifest.json').read_text())
    summary = json.loads((args.results / 'summary.json').read_text())
    cfg = Near24Config(**metadata['config']).validate()
    samples = [Path(sample['file']).stem for sample in package['samples']]
    hw = [cfg.bev_height, cfg.bev_width]
    if (package['model_sha256'] != metadata['model']['model_sha256'] or
            package['output_hw'] != hw or metadata['output_names'] != list(OUTPUT_CHANNELS) or
            not samples or len(set(samples)) != len(samples) or
            summary['native_tidl'] is not True or summary['frames'] != len(samples)):
        raise ValueError('Export, board package and result frame count must agree')
    torch.set_num_threads(2)
    records = []
    with torch.inference_mode():
        for name in samples:
            outputs = []
            for key, channels in OUTPUT_CHANNELS.items():
                values = np.fromfile(args.results / name / (key + '.bin'), dtype='<f4')
                if values.size != channels * hw[0] * hw[1] or not np.isfinite(values).all():
                    raise ValueError(f'Invalid native output {name}/{key}.bin')
                outputs.append(torch.from_numpy(values.reshape(1, channels, *hw)))
            boxes = decode_near24(tuple(outputs), cfg, score_floor=args.score)[0]
            records.append(dict(frame=name, boxes=boxes.tolist()))
    result = dict(
        columns=['x_m', 'y_m', 'z_m', 'length_m', 'width_m', 'height_m', 'yaw_rad',
                 'class_id', 'score', 'heading_confidence'],
        classes=CLASSES, score_threshold=args.score, rotated_nms_iou=cfg.nms_iou_threshold,
        max_detections=cfg.max_detections, frames=records,
    )
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
