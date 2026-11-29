#!/usr/bin/env python3
"""Compile one SDK 9.1 graph or compare held-out FP32 and x86 TIDL tensors."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from near24_tidl_calibration import (
    LIFT_PROJECTIONS, compiler_environment, lift_accumulation_features, lift_range_factors, lift_weight_features,
    require_identity_projections, verify_replay,
)

CONTRACT = 'raybev_lite_canonical_four_camera_tidl_near24_v1'
PATCHED_IMPORTER_SHA256 = '2b28cf9ed8869029130c842cbb49ee2cce01e4edcf5e23befc6c0ea032b7665f'
OBJECTNESS_FEATURES = (
    '/head/shared/act/Clip_output_0',
    '/head/classification/block/block.2/Clip_output_0',
    '/head/classification/act/Clip_output_0',
    'obj',
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def export_data(folder):
    metadata = json.loads((folder / 'export_report.json').read_text())
    if metadata['contract'] != CONTRACT:
        raise ValueError('Expected a near24 four-camera export')
    graph = folder / metadata['model']['file']
    if sha256(graph) != metadata['model']['model_sha256']:
        raise ValueError('ONNX graph hash mismatch')
    manifests = {}
    for name, split in (('calibration', 'train'), ('holdout', 'val')):
        path = folder / name / 'manifest.json'
        if sha256(path) != metadata['data_manifests'][name]:
            raise ValueError(f'{name} manifest hash mismatch')
        manifest = json.loads(path.read_text())
        tokens = {sample['token'] for sample in manifest['samples']}
        files = {sample['file'] for sample in manifest['samples']}
        if len(tokens) != len(manifest['samples']) or len(files) != len(tokens) or manifest['split'] != split:
            raise ValueError(f'Expected distinct {split} calibration/holdout input records')
        manifests[name] = manifest
    train = {sample['token'] for sample in manifests['calibration']['samples']}
    val = {sample['token'] for sample in manifests['holdout']['samples']}
    if train & val:
        raise ValueError('Train and validation tokens overlap')
    return metadata, graph, manifests


def checked_feed(folder, sample, metadata):
    path = folder / sample['file']
    if sha256(path) != sample['sha256']:
        raise ValueError(f'Feed hash mismatch: {path}')
    with np.load(path) as source:
        if set(source.files) != set(metadata['input_names']):
            raise ValueError(f'Unexpected camera input bindings: {path}')
        feed = {name: source[name] for name in metadata['input_names']}
    for name, value in feed.items():
        if (list(value.shape) != metadata['input_shape'] or value.dtype != np.float32 or
                not np.isfinite(value).all()):
            raise ValueError(f'Invalid camera input {name}: {path}')
    return feed


def single_partition(path, nodes):
    if not path.is_file():
        raise RuntimeError('SDK did not write an allowed-node manifest')
    fields = [int(value) for value in path.read_text().split()]
    if fields[:2] != [1, nodes] or sorted(fields[2:]) != list(range(nodes)):
        raise RuntimeError(f'SDK partitioning must contain every one of {nodes} ONNX nodes exactly once')


def session_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return options


def compiler_worker(args):
    metadata, graph, manifests = export_data(args.export)
    if not metadata['trained'] and not args.allow_probe:
        raise ValueError('Use --allow-probe for topology checks or partial training checkpoints')
    if 'TIDLCompilationProvider' not in ort.get_available_providers() or os.environ.get('SOC') != 'AM69A':
        raise RuntimeError('Use the TI SDK 9.1 ONNX Runtime and SOC=AM69A')
    tools = Path(os.environ['TIDL_TOOLS_PATH']).resolve()
    importer_sha = sha256(tools / 'tidl_model_import_onnx.so')
    if importer_sha != PATCHED_IMPORTER_SHA256:
        raise ValueError('Use the SDK 9.1 Gather, reshape-copy and nonnegative-Clip patched importer')
    if os.environ.get('RAYBEV_REMOVE_REDUNDANT_RESHAPE_COPY') != '1':
        raise ValueError('Enable RAYBEV_REMOVE_REDUNDANT_RESHAPE_COPY=1 for the patched importer')
    args.output.mkdir(parents=True)
    artifacts = args.output / 'artifacts'
    artifacts.mkdir()
    samples = manifests['calibration']['samples'][:args.max_samples]
    if not samples:
        raise ValueError('Require TRAIN calibration inputs')
    graph_proto = onnx.load(str(graph)).graph
    if args.preserve_lift_projection_scale:
        require_identity_projections(graph_proto)
    graph_nodes = graph_proto.node
    nodes = len(graph_nodes)
    if nodes != metadata['model']['nodes']:
        raise ValueError('ONNX node count mismatch')
    feature16 = list(metadata['feature16_lift'])
    if args.promote_heading:
        feature16.extend(metadata['feature16_heading_ablation'].values())
    if args.promote_objectness:
        feature16.extend(OBJECTNESS_FEATURES)
    if args.promote_lift_accumulation:
        feature16.extend(lift_accumulation_features(graph_proto, metadata['feature16_lift']))
    if args.promote_lift_weights:
        feature16.extend(lift_weight_features(graph_proto, metadata['feature16_lift']))
    feature16 = list(dict.fromkeys(feature16))
    available = {name for node in graph_nodes for name in node.output}
    available.update(tensor.name for tensor in graph_proto.initializer)
    missing_features = set(feature16) - available
    if missing_features:
        raise ValueError(f'Precision targets missing from ONNX graph: {sorted(missing_features)}')
    options = dict(
        tidl_tools_path=str(tools), artifacts_folder=str(artifacts.resolve()), tensor_bits=8,
        debug_level=1, accuracy_level=9,
        **{'advanced_options:calibration_frames': len(samples),
           'advanced_options:bias_clipping': 0,
           'advanced_options:activation_clipping': 0,
           'advanced_options:weight_clipping': 0,
           'advanced_options:bias_calibration': 0,
           'advanced_options:channel_wise_quantization': 0,
           'advanced_options:calibration_iterations': 1,
           'advanced_options:add_data_convert_ops': 3,
           'advanced_options:quantization_scale_type': 0,
           'advanced_options:output_feature_16bit_names_list': ','.join(feature16)},
    )
    session = ort.InferenceSession(str(graph), session_options(),
                                   providers=['TIDLCompilationProvider', 'CPUExecutionProvider'],
                                   provider_options=[options, {}])
    session.disable_fallback()
    # SDK 9.1 exposes the enclosing execution provider name even during
    # compilation. The generated allowed-node manifest records partitioning.
    single_partition(artifacts / 'allowedNode.txt', nodes)
    invoked = samples[-1:] if args.replay_calibration else samples
    for sample in invoked:
        feed = checked_feed(args.export / 'calibration', sample, metadata)
        session.run(None, feed)
        print(f'Calibrated {sample["file"]}', flush=True)
    del session
    raw_sha256 = None
    if args.replay_calibration:
        raw_files = list((artifacts / 'tempDir').glob('*_calib_raw_data.bin'))
        original = Path(os.environ['RAYBEV_NEAR24_REPLAY_RAW'])
        if len(raw_files) != 1 or sha256(raw_files[0]) != sha256(original):
            raise RuntimeError('Replayed calibration bytes differ from the verified cache')
        raw_sha256 = sha256(raw_files[0])
    single_partition(artifacts / 'allowedNode.txt', nodes)
    networks = [path for path in artifacts.glob('*_net.bin') if path.stat().st_size]
    bindings = [path for path in artifacts.glob('*_io_1.bin') if path.stat().st_size]
    if len(networks) != 1 or len(bindings) != 1:
        raise RuntimeError('Require exactly one compiled network and one compiled I/O binding')
    network, binding = networks[0], bindings[0]
    report = dict(
        status='COMPILED_PENDING_STATIC_AUDIT_BOARD_AND_ACCURACY', contract=CONTRACT,
        trained=metadata['trained'], single_graph_pass=True, subgraphs=1, nodes_offloaded=nodes,
        model_sha256=metadata['model']['model_sha256'], checkpoint_sha256=metadata['checkpoint_sha256'],
        network=network.name, network_sha256=sha256(network), binding=binding.name,
        binding_sha256=sha256(binding), importer_sha256=importer_sha,
        calibration_tokens=[row['token'] for row in samples], provider_options=options,
        board_executed=False, detection_accuracy_qualified=False,
    )
    if args.preserve_lift_projection_scale:
        report['scale_preserved_lift_projections'] = LIFT_PROJECTIONS
    if args.preserve_lift_accumulation_range:
        report['bounded_lift_accumulation'] = lift_range_factors(graph_proto, metadata['feature16_lift'])
    if raw_sha256:
        report['replayed_calibration_sha256'] = raw_sha256
    (args.output / 'compile_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Compiled {nodes}/{nodes} nodes in one TIDL graph. Static and device gates are pending.', flush=True)


def compile_graph(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    replay = None
    lift_bounds = None
    if args.replay_calibration or args.preserve_lift_accumulation_range:
        metadata, graph, manifests = export_data(args.export)
    if args.replay_calibration:
        samples = manifests['calibration']['samples'][:args.max_samples]
        replay = (verify_replay(args.replay_calibration, metadata, samples, checked_feed, args.export), len(samples))
    if args.preserve_lift_accumulation_range:
        lift_bounds = lift_range_factors(onnx.load(str(graph)).graph, metadata['feature16_lift'])
    with tempfile.TemporaryDirectory(prefix='near24-sdk91-calibration-') as scratch:
        run_compiler(args, compiler_environment(args, Path(scratch), replay, lift_bounds))


def run_compiler(args, env):
    process = subprocess.Popen([sys.executable, '-u', __file__, *sys.argv[1:], '--worker'],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    fatal = re.compile(r'\b[1-9]\d* ERRORS\b|Invalid Index|ERROR: |VX_ZONE_ERROR:\[|'
                       r'Segmentation fault|Aborted \(core dumped\)|Assertion `|'
                       r'Could not Allocate memory|TIDL_E_QUANT_STATS_NOT_AVAILABLE|'
                       r'TIDL_E_DATAFLOW_INFO_NULL|Results are all random|Unsupported onnxOpSetVersion')
    diagnostic = None
    with process.stdout:
        for line in process.stdout:
            print(line, end='', flush=True)
            if fatal.search(line):
                diagnostic = line.strip()
                process.terminate()
                break
    try:
        status = process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        status = process.wait()
    report = args.output / 'compile_report.json'
    if diagnostic or status or not report.is_file():
        args.output.mkdir(parents=True, exist_ok=True)
        failed = dict(status='COMPILER_REJECTED', single_graph_pass=False, compiler_exit_code=status,
                      diagnostic=diagnostic, board_executed=False, detection_accuracy_qualified=False)
        report.write_text(json.dumps(failed, indent=2) + '\n')
        raise RuntimeError(f'SDK compile failed. See {report}')


def compare_graph(args):
    metadata, graph, manifests = export_data(args.export)
    compiled = json.loads((args.compiled / 'compile_report.json').read_text())
    if not compiled['single_graph_pass'] or compiled['model_sha256'] != metadata['model']['model_sha256']:
        raise ValueError('The accelerator binary must come from this exact one-graph export')
    artifacts = args.compiled / 'artifacts'
    single_partition(artifacts / 'allowedNode.txt', metadata['model']['nodes'])
    for kind in ('network', 'binding'):
        if sha256(artifacts / compiled[kind]) != compiled[kind + '_sha256']:
            raise ValueError(f'Compiled {kind} hash mismatch')
    options = session_options()
    ref = ort.InferenceSession(str(graph), options, providers=['CPUExecutionProvider'])
    candidate = ort.InferenceSession(str(graph), options, providers=['TIDLExecutionProvider', 'CPUExecutionProvider'],
                                    provider_options=[dict(artifacts_folder=str(artifacts.resolve()),
                                                           tidl_tools_path=os.environ['TIDL_TOOLS_PATH']), {}])
    candidate.disable_fallback()
    if 'TIDLExecutionProvider' not in candidate.get_providers():
        raise RuntimeError('Require TIDL in the runtime session')
    samples = manifests['holdout']['samples'][:args.max_samples]
    names = metadata['output_names']
    args.output.mkdir(parents=True)
    totals = {name: [0., 0.] for name in names}
    for sample in samples:
        inputs = checked_feed(args.export / 'holdout', sample, metadata)
        expected = ref.run(names, inputs)
        actual = candidate.run(names, inputs)
        paired = {}
        for name, left, right in zip(names, expected, actual):
            if (left.shape[-3:] != right.shape[-3:] or left.size != right.size or
                    not np.isfinite(right).all()):
                raise ValueError(f'Invalid TIDL tensor {name}: {sample["file"]}')
            right = right.reshape(left.shape)
            totals[name][0] += float(np.square(left.astype(np.float64)-right).sum())
            totals[name][1] += float(np.square(left.astype(np.float64)).sum())
            paired['fp32_' + name], paired['tidl_' + name] = left, right
        np.savez(args.output / sample['file'], **paired)
        print(f'Compared {sample["file"]}', flush=True)
    report = dict(model_sha256=compiled['model_sha256'], network_sha256=compiled['network_sha256'],
                  samples=[sample['file'] for sample in samples],
                  relative_rmse={name: float(np.sqrt(error/max(denom, 1.e-30)))
                                 for name, (error, denom) in totals.items()},
                  provenance='host_tidl', board_executed=False)
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    compile_args = commands.add_parser('compile')
    compile_args.add_argument('--allow-probe', action='store_true')
    compile_args.add_argument('--promote-heading', action='store_true', help='Also promote shared and facing stem activations')
    compile_args.add_argument('--promote-objectness', action='store_true',
                              help='Also promote the shared output, classification stem and objectness logits')
    compile_args.add_argument('--preserve-lift-projection-scale', action='store_true',
                              help='Use the source signed INT8 scale for each packed lift identity projection')
    compile_args.add_argument('--promote-lift-accumulation', action='store_true',
                              help='Promote weighted lift products, reductions and output to INT16')
    compile_args.add_argument('--promote-lift-weights', action='store_true',
                              help='Promote the packed lift interpolation weight maps to INT16')
    compile_args.add_argument('--preserve-lift-accumulation-range', action='store_true',
                              help='Keep the weighted lift ranges large enough for the normalized interpolation')
    compile_args.add_argument('--sdk-rtos', type=Path, help='SDK 9.1 source tree for the host calibration hook')
    compile_args.add_argument('--replay-calibration', type=Path,
                              help='Reuse verified raw inputs from an earlier compile of the identical export')
    compile_args.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    compare_args = commands.add_parser('compare')
    compare_args.add_argument('--compiled', type=Path, required=True)
    for command in (compile_args, compare_args):
        command.add_argument('--export', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--max-samples', type=int, help='Limit the appropriate TRAIN or VAL split')
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error('Require positive sample limits')
    if args.command == 'compile':
        if args.preserve_lift_accumulation_range and not (
                args.preserve_lift_projection_scale and args.promote_lift_accumulation and args.promote_lift_weights):
            parser.error('Lift range preservation requires the projection scale fix and INT16 lift weights and sums')
        if (args.preserve_lift_projection_scale or args.replay_calibration) and args.sdk_rtos is None:
            parser.error('Supply --sdk-rtos for the SDK 9.1 calibration hook')
        (compiler_worker if args.worker else compile_graph)(args)
    else:
        compare_graph(args)


if __name__ == '__main__':
    main()
