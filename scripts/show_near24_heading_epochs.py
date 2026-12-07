#!/usr/bin/env python3
"""Show live training progress and completed heading epochs on the terminal."""

import argparse
import json
from pathlib import Path
import re
import time


PROGRESS = re.compile(
    r'Epoch (\d+/\d+) near24 (train|validation)[^|]*\|[^|]*\|\s*(\d+/\d+)\s+\[([^\]]+)\]'
)


def live_status(folder, finished, arms):
    for arm in reversed(arms):
        log = folder / f'{arm}.log'
        if arm in finished or not log.is_file():
            continue
        with log.open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 8192))
            lines = stream.read().decode('utf-8', errors='replace').splitlines()
        if any('Traceback (most recent call last)' in line for line in lines):
            return f'{arm} failed. See {log}.', True
        for line in reversed(lines):
            match = PROGRESS.search(line)
            if match:
                epoch, phase, batch, timing = match.groups()
                phase_eta = timing.split(',', 1)[0].partition('<')[2]
                eta = re.search(r'run_ETA=([^,\]]+)', timing)
                status = f'{arm} epoch {epoch} | {phase} batch {batch}'
                if phase_eta:
                    status += f' | phase ETA {phase_eta}'
                if eta and eta[1] != 'estimating':
                    status += f' | arm ETA {eta[1]}'
                return status, False
        return f'{arm} is initializing. See {log}.', False
    if finished and arms == ('candidate', 'control'):
        return 'Candidate complete. Waiting for the control to start.', False
    return 'Waiting for the training log and first completed epoch.', False


def show(folder, watch, arms=('candidate', 'control')):
    printed = set()
    last_status = None
    last_update = float('-inf')
    while True:
        finished = set()
        for arm in arms:
            run = folder / arm
            history = run / 'history.jsonl'
            if not history.exists():
                continue
            rows = [json.loads(line) for line in history.read_text().splitlines()]
            epochs = json.loads((run / 'recipe.json').read_text())['schedule']['epochs']
            if len(rows) == epochs:
                finished.add(arm)
            for row in rows:
                epoch = row['epoch']
                if (arm, epoch) in printed:
                    continue
                printed.add((arm, epoch))
                metrics = row['metrics']
                side = metrics['close_side_heading']['car']
                center = metrics['center24']
                car = center['joint']['classes']['car']
                ap = center['detection']['tight_macro_AP_by_distance']
                ring = metrics['20_to_24m']['joint']['classes']['car']
                flips = side['flip_count'] / max(side['matched_count'], 1)
                phase_time = row['train']['seconds'] + row['validation']['seconds']
                remaining = (epochs - epoch) * sum(
                    x['train']['seconds'] + x['validation']['seconds'] for x in rows[max(0,epoch-3):epoch]
                ) / min(3, epoch)
                false_positives = car['prediction_count'] - car['matched_count']
                p90 = car['center_p90_m']
                center_error = '—' if p90 is None else f'{100 * p90:.1f} cm'
                rates = [car['recall_at_0_5m'], car['precision_at_0_5m']]
                recall_precision = '/'.join('—' if value is None else f'{value:.1%}' for value in rates)
                prefix = f'{arm} epoch {epoch}/{epochs}'
                print(f'{prefix} | close-side heading ≤30° {side["directed_hits"]}/{side["gt_count"]} '
                      f'| flips {flips:.1%} | car recall/precision {recall_precision} '
                      f'| car false positives {false_positives} '
                      f'| car P90 center {center_error}', flush=True)
                print(f'  AP @25/50 cm {ap["0.25"]:.1%}/{ap["0.5"]:.1%} '
                      f'| car full poses 20–24 m {ring["joint_tp"]}/{ring["gt_count"]} '
                      f'| epoch {phase_time / 60:.1f} min | arm ETA {remaining / 60:.0f} min', flush=True)
                if 'oblique_unseen_close_side_heading' in metrics:
                    oblique = metrics['oblique_unseen_close_side_heading']['car']
                    print(f'  Oblique close-side cars on unseen tracks within 30° '
                          f'{oblique["directed_hits"]}/{oblique["gt_count"]}', flush=True)
                if 'car_longitudinal_heading' in center:
                    direction = center['car_longitudinal_heading']
                    counts = ' | '.join(f'{name} {values["correct_polarity"]}/{values["matches"]}'
                                        for name, values in direction.items())
                    print(f'  Car heading polarity among 50 cm matches | {counts}', flush=True)
                    backward = direction['backward']
                    print(f'  Backward car heading within 30° {backward["within_30"]}/{backward["labels"]} labels',
                          flush=True)
                if 'car_heading_at_gt_centers' in metrics:
                    print(f'  Train {row["train"]["frames_per_second"]:.1f} frames/s | '
                          f'car false positives/frame {false_positives / row["validation"]["frames"]:.2f}', flush=True)
                    oracle = metrics['car_heading_at_gt_centers']
                    for name, values in oracle.items():
                        print(f'  Given the labeled center | {name} polarity '
                              f'{values["correct_polarity"]}/{values["labels"]} | '
                              f'axis ≤30° {values["axis_within_30"]}/{values["labels"]} | '
                              f'heading ≤30° {values["heading_within_30"]}/{values["labels"]}', flush=True)
                if 'forward_heading_track' in metrics:
                    review = metrics['forward_heading_track']
                    track = '/'.join(review['track'])
                    print(f'  Forward polarity | track {track} '
                          f'{review["focus"]["correct"]}/{review["focus"]["matches"]} | '
                          f'other tracks {review["others"]["correct"]}/{review["others"]["matches"]}', flush=True)
                if 'polarity_acceptance' in metrics:
                    car_ap = center['detection']['class_results'].get('car', {}).get('AP_by_distance', {}).get('0.5')
                    overall_flips = car.get('heading_flip_rate')
                    if car_ap is not None and overall_flips is not None:
                        print(f'  Car AP at 50 cm {car_ap:.2%} | overall car heading flips {overall_flips:.2%}',
                              flush=True)
                    failed = [name for name, passed in metrics['polarity_acceptance'].items() if not passed]
                    status = ', '.join(failed) if failed else 'all checks passed'
                    print(f'  Polarity acceptance | {status}', flush=True)
        if len(finished) == len(arms):
            return
        status, failed = live_status(folder, finished, arms)
        now = time.monotonic()
        if last_status is None or failed or (status != last_status and now - last_update >= 15):
            print(status, flush=True)
            last_status, last_update = status, now
        if failed:
            return 1
        if not watch:
            return
        time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--arm', action='append', help='Run subfolder and matching log name')
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f'Run directory does not exist: {args.folder}')
    try:
        arms = tuple(dict.fromkeys(args.arm)) if args.arm else ('candidate', 'control')
        raise SystemExit(show(args.folder, args.watch, arms))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
