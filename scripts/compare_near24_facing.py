#!/usr/bin/env python3
"""Compare the completed matched facing-supervision runs."""

import argparse
import json
from pathlib import Path


def read_run(path):
    recipe = json.loads((path / 'recipe.json').read_text())
    history = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
    schedule = recipe['schedule'].copy()
    weight = schedule.pop('facing_margin_weight', 0.)
    if recipe['partial_smoke_only'] or [row['epoch'] for row in history] != list(range(1, schedule['epochs'] + 1)):
        raise ValueError(f'Require a complete experiment at {path}')
    return (recipe['initialization'], recipe['provenance'], recipe['config'], schedule), weight, history[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('facing', type=Path)
    args = parser.parse_args()
    protocol, control_weight, control = read_run(args.control)
    other, facing_weight, facing = read_run(args.facing)
    if protocol != other or control_weight != 0 or facing_weight != .25:
        raise ValueError('Require matched control and facing runs with the planned weights')
    print(f'Final epoch {control["epoch"]}                       Control     Facing')
    scores = []
    for row in (control, facing):
        report = row['metrics']
        center = report['center24']
        car = center['joint']['classes']['car']
        if not car['matched_count']:
            raise ValueError('Car heading comparison requires matched car detections in both runs')
        ring = report['20_to_24m']['joint']['classes']['car']
        scores.append((car['recall_at_0_5m'], car['heading_flip_rate'], ring['joint_tp'],
                       center['joint']['macro_joint_F1']))
    for name, left, right in zip(('Car recall at 50 cm', 'Car heading flips among matches',
                                  'Full-pose car hits at 20–24 m', 'Class-average joint F1'), *scores):
        print(f'{name:36} {left:>9} {right:>10}' if isinstance(left, int)
              else f'{name:36} {left:>9.2%} {right:>10.2%}')
    (recall0, flips0, edge0, joint0), (recall1, flips1, edge1, joint1) = scores
    gates = {
        'Car recall loss at most 1 percentage point': recall1 >= recall0 - .01,
        'Car flips reduced by at least 2 percentage points': flips1 <= flips0 - .02,
        'More full-pose car hits at 20–24 m': edge1 > edge0,
        'Class-average joint F1 loss at most 1 percentage point': joint1 >= joint0 - .01,
    }
    for criterion, passed in gates.items():
        print(f'{"PASS" if passed else "FAIL"}  {criterion}')
    print('Advance facing candidate to TIDL validation.' if all(gates.values()) else
          'Keep the control as the continuation reference. Review the failed gates.')


if __name__ == '__main__':
    main()
