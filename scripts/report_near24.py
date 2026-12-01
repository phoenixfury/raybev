#!/usr/bin/env python3
"""Render a standalone HTML report from a near24 run directory."""

import argparse
from html import escape
import json
from pathlib import Path


def duration(seconds):
    if seconds is None:
        return 'estimating'
    minutes, seconds = divmod(round(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02d}m' if hours else f'{minutes}m {seconds:02d}s'


def chart(title, explanation, series):
    values = [(epoch, value) for _, points in series for epoch, value in points if value is not None]
    if not values:
        return ''
    end = max(epoch for epoch, _ in values)
    start = min(epoch for epoch, _ in values)
    high = max(value for _, value in values) or 1
    traces, legend = [], []
    for (label, points), color in zip(series, ('#007e83', '#7148bd', '#c55c18')):
        coords = [(25 + 350*(epoch-start)/max(end-start, 1), 133-115*value/high)
                  if value is not None else None for epoch, value in points]
        path, previous = '', None
        for coord in coords:
            if coord:
                x, y = coord
                path += f'{"L" if previous else "M"}{x:.1f},{y:.1f} '
                traces.append(f'<circle cx="{x}" cy="{y}" r="2.5" fill="{color}"/>')
            previous = coord
        traces.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        legend.append(f'<span style="color:{color}">{label}</span>')
    return (f'<section><h2>{title}</h2><p>{explanation}</p>'
            f'<svg viewBox="0 0 400 160" role="img" aria-label="{title} by epoch">'
            f'<path d="M25 18V133H375" fill="none" stroke="#b8c3cb"/>'
            f'<text x="28" y="15">{high:.3g}</text><text x="8" y="136">0</text>'
            f'<text x="25" y="152">Epoch {start}</text><text x="345" y="152">{end}</text>'
            + ''.join(traces) + '</svg><footer>' + ' · '.join(legend) + '</footer></section>')


def write_report(run, history, live=None):
    def points(get, scale=1):
        values = [(row['epoch'], get(row)) for row in history]
        return [(epoch, value*scale if value is not None else None) for epoch, value in values]

    def center(row):
        return row['metrics']['center24']

    def ap_at(row, distance):
        detection = center(row)['detection']
        recorded = detection.get('tight_macro_AP_by_distance', {}).get(distance)
        if recorded is not None:
            return recorded
        values = [(entry.get('AP_by_distance') or {}).get(distance)
                  for entry in detection.get('class_results', {}).values()]
        known = [value for value in values if value is not None]
        return sum(known) / len(known) if known else None

    sections = [
        chart('Car heading polarity (%)',
              'The forward and backward groups each use cars within 45° of that ego direction. Accuracy uses cars with a matched center within 50 cm.', [
                  (name.capitalize(), points(lambda row: center(row).get('car_longitudinal_heading', {})
                                             .get(name, {}).get('polarity_accuracy'), 100))
                  for name in ('forward', 'backward')]),
        chart('Detection AP (%)', 'Precision–recall score averaged across classes. A match needs the right class and a center within the indicated distance. Higher is better.', [
            (f'{distance} m', points(lambda row: ap_at(row, distance), 100))
            for distance in ('0.25', '0.5')]),
        chart('Joint detection and pose F1 (%)', 'A hit needs the right class, center within 0.5 m, heading within 30°, and each box dimension within a factor of 1.25. Misses and false alarms lower F1.', [
            ('24 m · classes equally weighted', points(lambda row: center(row)['joint']['macro_joint_F1'], 100)),
            ('20–24 m · classes equally weighted', points(lambda row: row['metrics']['20_to_24m']['joint']['macro_joint_F1'], 100))]),
        chart('Training throughput (frames/s)', 'Four-camera frames processed per second across all ranks. Validation includes decoding.', [
            ('Train', points(lambda row: row['train'].get('frames_per_second'))),
            ('Validation', points(lambda row: row['validation'].get('frames_per_second')))]),
        chart('Epoch time (minutes)', 'Wall-clock time spent in each phase.', [
            ('Train', points(lambda row: row['train'].get('seconds'), 1/60)),
            ('Validation', points(lambda row: row['validation'].get('seconds'), 1/60))]),
        chart('Skipped optimizer updates', 'AMP skipped these updates after detecting gradient overflow. Counts cover all ranks.', [
            ('Skipped updates', points(lambda row: row['train'].get('skipped_amp_steps')))]),
        chart('Loss', 'Optimization objective. Use the detection and pose metrics to judge accuracy.', [
            ('Train', points(lambda row: row['train']['loss'])),
            ('Validation', points(lambda row: row['validation']['loss']))]),
    ]
    if history and 'close_side_heading' in history[-1]['metrics']:
        def side_car(row):
            return row['metrics']['close_side_heading']['car']

        def flips(row):
            data = side_car(row)
            return data['flip_count'] / data['matched_count'] if data['matched_count'] else None

        sections[:0] = [
            chart('Close-side car heading (%)',
                  'Within 12 m. Heading hits use all labels. Flips are measured on matched detections.', [
                      ('Heading within 30°', points(lambda row: side_car(row)['directed_recall'], 100)),
                      ('Front/back flips', points(flips, 100))]),
            chart('Close-side car yaw error (degrees)',
                  'Mean directed heading error and unsigned body-axis error on matched detections.', [
                      ('Directed', points(lambda row: side_car(row)['directed_mae_deg'])),
                      ('Unsigned axis', points(lambda row: side_car(row)['axis_mae_deg']))]),
        ]
    latest = center(history[-1]) if history else None
    table = ''
    if latest:
        def fmt(value, factor=1, digits=1):
            return '—' if value is None else f'{value*factor:.{digits}f}'
        ring = history[-1]['metrics']['20_to_24m']['joint']['classes']
        for name, row in latest['joint']['classes'].items():
            ap = latest['detection']['class_results'].get(name, {}).get('AP_by_distance') or {}
            dimensions = row.get('dimension_mae_m')
            pose = f'{ring[name]["joint_tp"]}/{ring[name]["gt_count"]}' if ring[name]['gt_count'] else '—'
            table += '<tr>' + ''.join(f'<td>{value}</td>' for value in (
                name, row['gt_count'], fmt(ap.get('0.25'), 100), fmt(row['recall_at_0_5m'], 100),
                fmt(row.get('precision_at_0_5m'), 100), fmt(row['center_p90_m'], 100),
                fmt(dimensions[0] if dimensions else None, digits=2), fmt(row['heading_mean_deg']),
                fmt(row['heading_flip_rate'], 100), pose)) + '</tr>'
        table = (f'<section><h2>Per-class results · epoch {history[-1]["epoch"]}</h2>'
                 '<p>Center, length, and heading errors use matched detections. Full poses require the right class '
                 'and center within 50 cm, heading within 30°, and all dimensions within a factor of 1.25.</p>'
                 '<div class="scroll"><table><thead><tr><th>Class</th><th>Labels</th><th>AP @ 25 cm (%)</th>'
                 '<th>Recall @ 50 cm (%)</th><th>Precision @ 50 cm (%)</th><th>Center P90 (cm)</th>'
                 '<th>Length error (m)</th><th>Mean heading error (°)</th><th>Front/back flips (%)</th>'
                 '<th>Full poses 20–24 m</th>'
                 '</tr></thead><tbody>' + table + '</tbody></table></div></section>')
    status = escape(live or ('Snapshot of completed epochs' if history else 'Waiting for training metrics'))
    refresh = '<meta http-equiv="refresh" content="20">' if live else ''
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RayBEV training metrics</title>
<style>body{{font:15px system-ui;margin:30px auto;padding:0 18px;max-width:1100px;color:#172735;background:#f4f7f8}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}}
section{{padding:16px;background:white;border:1px solid #dae3e8;border-radius:9px;margin-bottom:14px}}
h2{{font-size:17px;margin:0}}p{{color:#415766}}svg{{width:100%}}svg text{{font-size:10px;fill:#415766}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;text-align:right}}td,th{{padding:8px;border-bottom:1px solid #dae3e8}}
td:first-child,th:first-child{{text-align:left}}</style>
<h1>RayBEV training metrics</h1><p>{status}</p>{table}<main>{''.join(sections)}</main></html>'''
    path = run / 'metrics.html'
    temp = path.with_suffix('.html.tmp')
    temp.write_text(page, encoding='utf-8')
    temp.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    history = [json.loads(line) for line in (args.run/'history.jsonl').read_text().splitlines() if line.strip()]
    write_report(args.run, history)
    print(args.run/'metrics.html')
