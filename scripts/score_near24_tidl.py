#!/usr/bin/env python3
"""Apply the 24 m detection and heading protocol to paired FP32/TIDL outputs."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
import torch

from raybev.config import ModelConfig
from raybev.detection import decode_detections
from raybev.near24 import Near24Config, decode_near24
from raybev.near24_metrics import compare_quantized, evaluate_near24
from tidl_near24 import checked_feed, export_data, session_options, sha256


def decode_v4(session, feed, cfg):
    cls, off, z, dim, yaw, quality, direction, obj = [
        torch.from_numpy(value) for value in session.run(
            ['cls', 'off', 'z', 'dim', 'yaw', 'qual', 'dir', 'obj'], feed)]
    bins = direction.shape[1]
    b, _, h, w = yaw.shape
    selected = direction.argmax(1)
    local = yaw.reshape(b, bins, 2, h, w).gather(
        1, selected[:, None, None].expand(-1, 1, 2, -1, -1))[:, 0]
    angle = selected.float()*(2*torch.pi/bins) + torch.atan2(local[:, 0], local[:, 1])
    reg = torch.cat((off, z, dim, torch.stack((angle.sin(), angle.cos()), 1)), 1)
    detection = decode_detections((cls, reg, quality, obj), cfg, score_threshold=.01)[0]
    # V4's mode selection lacks a comparable confidence scale.
    return torch.cat((detection, torch.zeros_like(detection[:, :1])), 1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'compiled', 'paired', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--static-report', type=Path)
    parser.add_argument('--v4-export', type=Path, help='Pinned padded V4 export, evaluated in FP32 on the same holdout')
    parser.add_argument('--board-package', type=Path, help='Original staged package used for the board test')
    parser.add_argument('--board-results', type=Path, help='Copied result directory from the board test')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new report path')
    if bool(args.board_package) != bool(args.board_results):
        parser.error('Supply both the board package and its result directory')
    metadata, _, manifests = export_data(args.export)
    cfg = Near24Config(**metadata['config']).validate()
    compiled = json.loads((args.compiled / 'compile_report.json').read_text())
    paired = json.loads((args.paired / 'manifest.json').read_text())
    if (paired['model_sha256'] != metadata['model']['model_sha256'] or not compiled['single_graph_pass'] or
            paired['model_sha256'] != compiled['model_sha256'] or paired['network_sha256'] != compiled['network_sha256'] or
            sha256(args.compiled / 'artifacts' / compiled['network']) != compiled['network_sha256']):
        raise ValueError('Paired tensors must use this model and compiled binary')
    static_pass = False
    if args.static_report:
        static = json.loads(args.static_report.read_text())
        if static['network_sha256'] != compiled['network_sha256']:
            raise ValueError('Static audit belongs to a different binary')
        static_pass = static['static_pass']
    holdout = {row['file']: row for row in manifests['holdout']['samples']}
    if not paired['samples'] or len(set(paired['samples'])) != len(paired['samples']):
        raise ValueError('Require distinct paired holdout frames')
    evaluated = paired['samples']
    board_timing = None
    if args.board_results:
        package = json.loads((args.board_package / 'manifest.json').read_text())
        if (package['network_sha256'] != compiled['network_sha256'] or
                package['model_sha256'] != compiled['model_sha256'] or
                sha256(args.board_package / 'network.bin') != compiled['network_sha256']):
            raise ValueError('Board package belongs to a different compiled graph')
        board_timing = json.loads((args.board_results / 'summary.json').read_text())
        evaluated = [row['file'] for row in package['samples']]
        if (len(evaluated) != board_timing['frames'] or not board_timing['native_tidl'] or
                not set(evaluated) <= set(paired['samples']) or any(
                    row != holdout[row['file']] for row in package['samples'])):
            raise ValueError('Board report does not cover the paired holdout inputs')
    if args.v4_export:
        v4 = json.loads((args.v4_export / 'export_report.json').read_text())
        graph = args.v4_export / v4['model']['file']
        if sha256(graph) != v4['model']['model_sha256'] or (
                v4['canonical_calibration_sha256'] != metadata['provenance']['canonical_calibration_sha256']):
            raise ValueError('V4 baseline ONNX or canonical calibration mismatch')
        legacy_cfg = replace(ModelConfig(**v4['config']), backbone='resnet18', heading_bins=0,
                             facing_loss='unit_vector').validate()
        legacy = ort.InferenceSession(str(graph), session_options(), providers=['CPUExecutionProvider'])
    else:
        legacy = None
    predictions = dict(fp32=[], tidl=[])
    if legacy:
        predictions['v4_fp32'] = []
    if board_timing:
        predictions['board'] = []
        board_rmse = {}
    truths, identities = [], []
    torch.set_num_threads(2)
    for name in evaluated:
        row = holdout[name]
        truths.append(np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 8))
        identities.append([tuple(key) if key is not None else None for key in row['track_keys']])
        with np.load(args.paired / name) as raw:
            for mode in ('fp32', 'tidl'):
                outputs = tuple(torch.from_numpy(raw[mode+'_'+key]) for key in metadata['output_names'])
                predictions[mode].append(decode_near24(outputs, cfg)[0].numpy())
            if board_timing:
                actual = []
                errors = {}
                for key in metadata['output_names']:
                    ref = raw['tidl_'+key]
                    output_path = args.board_results / Path(name).stem / (key + '.bin')
                    board = np.fromfile(output_path, dtype='<f4').reshape(ref.shape)
                    if not np.isfinite(board).all():
                        raise ValueError(f'Invalid board output {output_path}')
                    errors[key] = float(np.linalg.norm(board-ref)/max(np.linalg.norm(ref), 1.e-20))
                    actual.append(torch.from_numpy(board))
                predictions['board'].append(decode_near24(actual, cfg)[0].numpy())
                board_rmse[name] = errors
        if legacy:
            feed = checked_feed(args.export / 'holdout', row, metadata)
            with torch.inference_mode():
                predictions['v4_fp32'].append(decode_v4(legacy, feed, legacy_cfg))
    reports = {name: evaluate_near24(boxes, truths, identities) for name, boxes in predictions.items()}
    task = compare_quantized(reports['fp32'], reports['tidl'])
    result = dict(
        model_sha256=compiled['model_sha256'], network_sha256=compiled['network_sha256'],
        tokens=[holdout[name]['token'] for name in evaluated], evaluations=reports, task_gates=task,
        static_pass=static_pass, compiled_trained_checkpoint=compiled['trained'],
        host_preflight_pass=bool(static_pass and compiled['trained'] and task['supported_classes_pass']),
        board_outputs_evaluated=bool(board_timing), detection_accuracy_qualified=False,
    )
    if board_timing:
        result['board_runtime'] = board_timing
        result['board_vs_host_relative_rmse'] = board_rmse
        result['board_task_gates'] = compare_quantized(reports['fp32'], reports['board'])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(task, indent=2))


if __name__ == '__main__':
    main()
