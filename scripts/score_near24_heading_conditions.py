#!/usr/bin/env python3
"""Evaluate three near24 heading checkpoints on fixed close-side image probes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.geometry import load_cameras, project_fisheye
from raybev.near24 import decode_near24, load_checkpoint
from raybev.near24_heading_focus import blur_view, close_side_mask, heading_view_report, wet_view
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


ARMS = ('control', 'facing', 'weather')


def probe_frames(dataset, cameras, per_drive):
    groups = defaultdict(list)
    for index, (row, boxes) in enumerate(zip(dataset.rows, dataset.boxes)):
        if row['metainfo']['temporal_split'] != 'val':
            raise ValueError('Condition probes use the pinned validation split')
        boxes = boxes.numpy()
        selected = boxes[close_side_mask(boxes) & np.isin(boxes[:, 7], (0, 3, 4, 5))]
        candidates = []
        for camera in (2, 3):
            _, visible, theta = project_fisheye(selected[:, :3], cameras[camera])
            on_side = selected[:, 1] >= 0 if camera == 2 else selected[:, 1] < 0
            count = int((visible & on_side & (theta <= np.deg2rad(95.))).sum())
            if count:
                candidates.append((count, camera))
        if candidates:
            groups[str(row['metainfo']['sequence_id'])].append((index, max(candidates)[1]))
    return [items[i] for sequence, items in sorted(groups.items())
            for i in np.linspace(0, len(items)-1, min(per_drive, len(items)), dtype=int)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('experiment', 'root', 'val-ann', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--per-drive', type=int, default=20)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.per_drive < 1 or args.output.exists():
        parser.error('Choose a positive probe count and new output')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    folder = args.experiment / 'control'
    source, canonical = folder / 'source_calibration.json', folder / 'canonical_calibration.json'
    records = {}
    models = {}
    for arm in ARMS:
        path = args.experiment / arm / 'best_reliable.pt'
        model, state = load_checkpoint(path, canonical)
        checks = (('val_annotations_sha256', args.val_ann), ('source_calibration_sha256', source))
        if any(state['provenance'][key] != sha256(path) for key, path in checks):
            raise ValueError(f'Checkpoint provenance differs for {arm}')
        records[arm] = dict(epoch=state['epoch'], checkpoint_sha256=sha256(path))
        models[arm] = model.to(args.device)
    data = RosaCombinedDataset(args.root, args.val_ann.resolve(), calibration=source,
                               canonical_calibration=canonical, cfg=models['control'].cfg)
    subset = probe_frames(data, load_cameras(canonical), args.per_drive)
    if not subset:
        raise ValueError('No close side-view probe frames')
    operations = {'clean': None, 'blur': blur_view, 'wet': wet_view}
    results = {arm: {mode: [] for mode in operations} for arm in ARMS}
    truth, probes = [], []
    with torch.inference_mode():
        for count, (index, camera) in enumerate(subset, 1):
            views, _, token = data[index]
            views = views[None].to(args.device)
            probes.append(dict(token=token, camera=camera))
            truth.append(data.boxes[index].numpy())
            for mode, operation in operations.items():
                inputs = views
                if operation:
                    inputs = views.clone()
                    inputs[0, camera] = operation(inputs[0, camera], random.Random(f'near24-probe:{token}:{mode}'))
                for arm, model in models.items():
                    results[arm][mode].append(decode_near24(model(inputs), model.cfg, score_floor=.1)[0].cpu().numpy())
            if count % 20 == 0:
                print(f'{count}/{len(subset)} probe frames', flush=True)
    scores = {arm: {mode: heading_view_report(boxes, truth) for mode, boxes in modes.items()}
              for arm, modes in results.items()}
    with args.output.open('x') as stream:
        json.dump(dict(weights=records, val_sha256=sha256(args.val_ann), frames=probes, scores=scores),
                  stream, indent=2, allow_nan=False)
        stream.write('\n')
    for arm, modes in scores.items():
        for mode, counts in modes.items():
            car = counts['car']
            print(f'{arm:8} {mode:5} within 30° {car["directed_hits"]}/{car["gt_count"]} | '
                  f'front/back flips {car["flip_count"]}/{car["matched_count"]} | '
                  f'axis MAE {car["axis_mae_deg"]}')


if __name__ == '__main__':
    main()
