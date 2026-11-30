#!/usr/bin/env python3
"""Select candidate host settings using only the development replay drives."""

import argparse
import json
from pathlib import Path


def choose_cutoffs(reference, candidate):
    thresholds = candidate['thresholds']
    operating = thresholds.index(.10)
    cutoffs = {}
    total_false = 0
    for label in ('car', 'truck', 'van', 'bus'):
        raw = reference['splits']['center24'][label]
        trial = candidate['splits']['center24'][label]
        minimum = raw['matched'][operating]
        if label == 'car':
            minimum -= int(.01 * raw['gt_count'])
        if minimum <= 0:
            cutoffs[label] = .10
            total_false += trial['predicted'][operating] - trial['matched'][operating]
            continue
        choices = [(predict - match, -match, score)
                   for score, predict, match in zip(thresholds, trial['predicted'], trial['matched'])
                   if .10 <= score <= .30 and match >= minimum]
        if not choices:
            return None
        false_alarms, _, score = min(choices)
        cutoffs[label] = score
        total_false += false_alarms
    return total_false, cutoffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ablations', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    doc = json.loads(args.ablations.read_text())
    data = doc['metrics']['development']
    choices = []
    for name in ('baseline', 'duplicates', 'confirm85', 'confirm70'):
        selected = choose_cutoffs(data['baseline']['sweep'], data[name]['sweep'])
        if selected is not None:
            false_alarms, cutoffs = selected
            choices.append((false_alarms, name != 'baseline', name, cutoffs))
    _, _, name, cutoffs = min(choices)
    profile = dict(doc['profiles'][name], thresholds=cutoffs)
    heading = []
    for candidate in ('motion', 'course', 'consensus'):
        row = data[candidate]['paired']['car']
        if row['flips'][1] < row['flips'][0] and row['yaw_mae_deg'][1] < row['yaw_mae_deg'][0]:
            heading.append((row['yaw_mae_deg'][1] - row['yaw_mae_deg'][0], candidate))
    if heading:
        profile.update(doc['profiles'][min(heading)[1]])
    centers = []
    for candidate in ('center', 'stationary', 'radial'):
        row = data[candidate]['paired']['car']
        if row['center_mae_m'][1] < row['center_mae_m'][0] and row['center_p90_m'][1] <= row['center_p90_m'][0]:
            centers.append((row['center_mae_m'][1] - row['center_mae_m'][0], candidate))
    if centers:
        profile.update(doc['profiles'][min(centers)[1]])
    with args.output.open('x') as stream:
        json.dump(profile, stream, indent=2)
        stream.write('\n')
    print(json.dumps(profile, indent=2))


if __name__ == '__main__':
    main()
