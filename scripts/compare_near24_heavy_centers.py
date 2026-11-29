#!/usr/bin/env python3
"""Report detection and geometry-matched results for the heavy center experiment."""

import argparse
import json
from pathlib import Path


def read_run(path):
    recipe = json.loads((path / 'recipe.json').read_text())
    history = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
    return recipe, {row['epoch']: row['metrics'] for row in history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    control, reference = read_run(args.experiment / 'control')
    weighted, treatment = read_run(args.experiment / 'weighted')
    multiplier = weighted['schedule'].pop('heavy_objectness_multiplier', None)
    if control != weighted or multiplier != 2 or control['partial_smoke_only']:
        raise ValueError('Expected matched full runs with a twofold heavy objectness treatment')
    shared = sorted(set(reference) & set(treatment))
    if not shared:
        raise ValueError('Wait for a shared completed epoch')
    print('Class-agnostic and correct-class matches within 50 cm at score 0.10')
    for epoch in shared:
        for arm, report in (('control', reference[epoch]), ('weighted', treatment[epoch])):
            center = report['center24']
            cm = center['geometry_matched_confusion']
            print(f'Epoch {epoch} {arm}')
            for name in ('car', 'truck', 'van', 'bus'):
                row = center['joint']['classes'][name]
                geometry = sum(cm['counts_gt_rows_prediction_columns'][cm['classes'].index(name)])
                ring = report['20_to_24m']['joint']['classes'][name]
                print(f'  {name:5} GT {row["gt_count"]:4} | geometry {geometry:4} | '
                      f'correct class {row["matched_count"]:4}/{row["prediction_count"]:<4} predictions | '
                      f'20–24 m full pose {ring["joint_tp"]}/{ring["gt_count"]}')


if __name__ == '__main__':
    main()
