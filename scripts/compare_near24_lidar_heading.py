#!/usr/bin/env python3
"""Compare matched near24 label and heavy-view sampling runs."""

import argparse
import json
from pathlib import Path


ARMS = ('control', 'reviewed', 'diverse')
VEHICLES = ('car', 'truck', 'van', 'bus')


def read_run(path):
    recipe = json.loads((path / 'recipe.json').read_text())
    history = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
    if (recipe['partial_smoke_only'] or
            [row['epoch'] for row in history] != list(range(1, recipe['schedule']['epochs'] + 1))):
        raise ValueError(f'{path} needs all planned epochs before comparison')
    return recipe, history


def validate_runs(runs):
    control, reviewed, diverse = [recipe for recipe, _ in runs]
    for recipe, history in runs:
        if recipe['initialization']['checkpoint_epoch'] != 14:
            raise ValueError('The runs must initialize from epoch 14')
        for key in ('sha256', 'checkpoint_epoch'):
            if recipe['initialization'][key] != control['initialization'][key]:
                raise ValueError(f'Initialization mismatch for {key}')
        for key in ('source_calibration_sha256', 'canonical_calibration_sha256', 'val_annotations_sha256'):
            if recipe['provenance'][key] != control['provenance'][key]:
                raise ValueError(f'Dataset or camera mismatch for {key}')
        schedule = recipe['schedule'].copy()
        schedule.pop('diverse_heavy_sampling', None)
        if schedule != control['schedule']:
            raise ValueError('Training schedules must match')
        for expected, row in zip(runs[0][1], history):
            for section in ('train', 'validation'):
                if row[section]['frames'] != expected[section]['frames']:
                    raise ValueError(f'Unmatched {section} frame count at epoch {row["epoch"]}')
            attempts = sum(row['train'][key] for key in ('steps', 'skipped_amp_steps'))
            expected_attempts = sum(expected['train'][key] for key in ('steps', 'skipped_amp_steps'))
            if attempts != expected_attempts:
                raise ValueError(f'Unmatched optimizer update budget at epoch {row["epoch"]}')
    if (reviewed['provenance'] != diverse['provenance'] or reviewed['config'] != diverse['config'] or
            reviewed['schedule'].get('diverse_heavy_sampling') or
            not diverse['schedule'].get('diverse_heavy_sampling') or
            reviewed['initialization']['source_train_annotations_sha256'] !=
            control['provenance']['train_annotations_sha256']):
        raise ValueError('Require control, reviewed TRAIN labels, and the same labels with diversified sampling')
    if reviewed['config']['size_reference'] != control['config']['size_reference']:
        raise ValueError('Size decoding references must match')


def report_rows(reports):
    for name in VEHICLES:
        for title, key, fmt in (
            ('Recall within 50 cm', 'recall_at_0_5m', '.2%'),
            ('Precision within 50 cm', 'precision_at_0_5m', '.2%'),
            ('P90 center error (m)', 'center_p90_m', '.3f'),
            ('Front/back flips among matches', 'heading_flip_rate', '.2%'),
        ):
            values = [report['center24']['joint']['classes'][name].get(key) for report in reports]
            yield f'{name.title()} {title.lower()}', [format(value, fmt) if value is not None else '—' for value in values]
        dimensions = [report['center24']['joint']['classes'][name]['dimension_mae_m'] for report in reports]
        yield f'{name.title()} length error on matches (m)', [f'{d[0]:.2f}' if d else '—' for d in dimensions]
        ring = [report['20_to_24m']['joint']['classes'][name] for report in reports]
        yield f'{name.title()} full poses at 20–24 m', [f'{g["joint_tp"]}/{g["gt_count"]}' for g in ring]


def gates(reference, candidate):
    old = reference['center24']['joint']
    new = candidate['center24']['joint']
    x, y = old['classes']['car'], new['classes']['car']
    ring_ref, ring_test = (report['20_to_24m']['joint']['classes']['car'] for report in (reference, candidate))
    return {
        'Car recall loss at most 1 point': y['recall_at_0_5m'] >= x['recall_at_0_5m'] - .01,
        'Car flips reduced by at least 2 points': y['heading_flip_rate'] is not None and
            x['heading_flip_rate'] is not None and y['heading_flip_rate'] <= x['heading_flip_rate'] - .02,
        'More full-pose cars at 20–24 m': ring_test['joint_tp'] > ring_ref['joint_tp'],
        'Class-average full-pose F1 loss at most 1 point': new['macro_joint_F1'] >= old['macro_joint_F1'] - .01,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    runs = [read_run(args.experiment / arm) for arm in ARMS]
    validate_runs(runs)
    reports = [history[-1]['metrics'] for _, history in runs]
    print(f'Final epoch {runs[0][1][-1]["epoch"]} on the pinned validation split')
    print(f'{"Measurement":52} ' + ' '.join(f'{arm:>10}' for arm in ARMS))
    for field, label in (('steps', 'Applied optimizer updates across ranks'),
                         ('skipped_amp_steps', 'Skipped AMP updates across ranks')):
        counts = [sum(entry['train'][field] for entry in history) for _, history in runs]
        print(f'{label:52} ' + ' '.join(f'{count:>10}' for count in counts))
    for label, values in report_rows(reports):
        print(f'{label:52} ' + ' '.join(f'{text:>10}' for text in values))
    for arm, report in zip(ARMS[1:], reports[1:]):
        print(f'\n{arm.title()} vs control')
        for name, passed in gates(reports[0], report).items():
            print(f'{"PASS" if passed else "FAIL"}  {name}')
    print('\nConfirm heavy-vehicle dimensions and heading on independently labeled drives.')


if __name__ == '__main__':
    main()
