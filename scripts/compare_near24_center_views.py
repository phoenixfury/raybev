#!/usr/bin/env python3
"""Compare matched near24 center views and recall at the control's precision."""

import argparse
from pathlib import Path

from compare_near24_heavy_centers import read_run


VEHICLES = ('car', 'truck', 'van', 'bus')


def at_control_precision(reference, trial, thresholds):
    slot = thresholds.index(.1)
    hits, predictions = reference['matched'][slot], reference['predicted'][slot]
    if not hits:
        return '—'
    candidates = [(tp, -n, score) for tp, n, score in zip(trial['matched'], trial['predicted'], thresholds)
                  if n and tp * predictions >= hits * n]
    if not candidates:
        return 'no cutoff reaches control precision'
    tp, negative_count, score = max(candidates)
    return f'{tp}/{trial["gt_count"]} GT at score {score:.2f} ({tp / -negative_count:.1%} precision)'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    control, reference = read_run(args.experiment / 'control')
    neighbor, treatment = read_run(args.experiment / 'neighbor')
    if (control['schedule'].pop('center_view_probability', None) != 0 or
            neighbor['schedule'].pop('center_view_probability', None) != .5 or
            control != neighbor or control['partial_smoke_only']):
        raise ValueError('Expected matched full runs with the same eligibility manifest')
    shared = sorted(set(reference) & set(treatment))
    if not shared:
        raise ValueError('Wait for a shared completed epoch')
    for epoch in shared:
        baseline, candidate = reference[epoch], treatment[epoch]
        print(f'\nEpoch {epoch} | control → neighbor')
        for split in ('center24', '20_to_24m'):
            print('Within 24 m' if split == 'center24' else '20–24 m')
            for name in VEHICLES:
                left, right = (m[split]['joint']['classes'][name] for m in (baseline, candidate))
                sweep_left, sweep_right = (m['center_precision_sweep'] for m in (baseline, candidate))
                matched = at_control_precision(sweep_left['splits'][split][name],
                                               sweep_right['splits'][split][name], sweep_right['thresholds'])
                print(f'  {name:5} correct-class matches at 0.10 '
                      f'{left["matched_count"]}/{left["prediction_count"]} → '
                      f'{right["matched_count"]}/{right["prediction_count"]} predictions | '
                      f'full poses {left["joint_tp"]} → {right["joint_tp"]} of {left["gt_count"]} GT | '
                      f'neighbor recall at control precision {matched}')
        confusion = [report['center24']['geometry_matched_confusion'] for report in (baseline, candidate)]
        for name in VEHICLES:
            counts = [sum(cm['counts_gt_rows_prediction_columns'][cm['classes'].index(name)])
                      for cm in confusion]
            print(f'  {name:5} class-agnostic matches at 0.10 {counts[0]} → {counts[1]}')
        flips = [report['center24']['joint']['classes']['car']['heading_flip_rate']
                 for report in (baseline, candidate)]
        print('  Car heading flips ' + ' → '.join('—' if rate is None else f'{rate:.2%}' for rate in flips))


if __name__ == '__main__':
    main()
