#!/usr/bin/env python3
"""Compare front/rear fine-tuning arms at matching epochs."""

import argparse
import json
from pathlib import Path


ARMS = ('control', 'facing', 'weather')


def load_run(path):
    recipe = json.loads((path / 'recipe.json').read_text())
    history = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
    schedule = recipe['schedule']
    arm = schedule.pop('verified_facing_weight'), schedule.pop('side_corruption_probability')
    if recipe['partial_smoke_only'] or not history:
        raise ValueError(f'Expected a trained run at {path}')
    return recipe, arm, {row['epoch']: row for row in history}


def metrics(row):
    report = row['metrics']
    car = report['center24']['joint']['classes']['car']
    side = report['close_side_heading']['car']
    outer = report['20_to_24m']['joint']['classes']['car']
    return car, side, outer


def percent(flips, matched):
    return flips / matched if matched else None


def delta_heading(control, candidate):
    a, side_a, _ = metrics(control)
    b, side_b, _ = metrics(candidate)
    old = percent(side_a['flip_count'], side_a['matched_count'])
    new = percent(side_b['flip_count'], side_b['matched_count'])
    if old is None or new is None:
        return False
    return (old - new >= .02 and side_b['directed_hits'] > side_a['directed_hits'] and
            b['recall_at_0_5m'] >= a['recall_at_0_5m'] - .01 and
            b['precision_at_0_5m'] >= a['precision_at_0_5m'] - .01)


def display(name, row):
    car, side, outer = metrics(row)
    flip = percent(side['flip_count'], side['matched_count'])
    flip_str = f'{flip:.2%}' if flip is not None else '—'
    yaw = side['directed_mae_deg']
    axis = side['axis_mae_deg']
    yaw_str, axis_str = (f'{angle:.1f}°' if angle is not None else '—' for angle in (yaw, axis))
    print(f'{name:8} <=30° {side["directed_hits"]:4}/{side["gt_count"]:<4} | flips {flip_str:>6} '
          f'({side["flip_count"]}/{side["matched_count"]}) | yaw/axis {yaw_str}/{axis_str} | '
          f'car recall/precision {car["recall_at_0_5m"]:.2%}/{car["precision_at_0_5m"]:.2%} | '
          f'car FP {car["prediction_count"]-car["matched_count"]} | '
          f'20–24 m full poses {outer["joint_tp"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    runs = [load_run(args.experiment / name) for name in ARMS]
    if ([run[1] for run in runs] != [(0., 0.), (1., 0.), (1., .4)] or
            any(run[0] != runs[0][0] for run in runs)):
        raise ValueError('Expected matched checkpoint, TRAIN, VAL, evidence, and schedule')
    shared = sorted(set.intersection(*(set(run[2]) for run in runs)))
    for epoch in shared:
        print(f'\nEpoch {epoch} | close side means at most 12 m and 40–140° to the vehicle axis')
        rows = [run[2][epoch] for run in runs]
        for name, row in zip(ARMS, rows):
            display(name, row)
        for name, row in zip(ARMS[1:], rows[1:]):
            print(f'  {name} vs control clean heading gate {"PASS" if delta_heading(rows[0], row) else "FAIL"}')
    print('\nCheck fixed blur and wet-lens probes with score_near24_heading_conditions.py.')


if __name__ == '__main__':
    main()
