#!/usr/bin/env python3
"""Export one fixed image-to-predictions ONNX graph and disjoint canonical feeds."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch

from raybev.config import CLASSES
from raybev.near24 import (ARCHITECTURE, CAMERA_FRONT_ARCHITECTURE, BACKBONES, LIFT_VARIANTS, INPUT_NAMES, OUTPUT_CHANNELS, Near24Config,
                           Near24Export, Near24Network, canonical_bgr, load_checkpoint)
from raybev.near24_metrics import track_keys
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


CONTRACT = 'raybev_lite_canonical_four_camera_tidl_near24_v1'
OUTPUT_SEMANTICS = dict(cls='class_logits', off='continuous_bev_cell_offsets', z='box_center_z_m',
                        dim='log_size_over_training_reference', axis='sin_cos_double_yaw',
                        qual='quality_logit', front='signed_sin_cos_front_vector', obj='objectness_logit')


def choose_frames(dataset, keys, count, seed, *, excluded_sequence=None):
    """Prioritize rare classes and distinct tracks, then fill with seeded frames."""
    eligible = [i for i, row in enumerate(dataset.rows) if row['metainfo']['sequence_id'] != excluded_sequence]
    if not 1 <= count <= len(eligible):
        raise ValueError(f'Requested {count} samples from {len(eligible)} frames on this rig')
    order = np.random.RandomState(seed).permutation(eligible).tolist()
    classes = [boxes[:, 7].int().tolist() for boxes in dataset.boxes]
    selected = {}
    per_class = max(1, count // (2 * len(CLASSES)))
    for cls in sorted(range(len(CLASSES)), key=lambda index: dataset.gt_counts[CLASSES[index]]):
        seen = set()
        extra = 0
        for index in order:
            if len(selected) == count or extra == per_class:
                break
            identities = {key for label, key in zip(classes[index], keys[index]) if label == cls}
            if cls not in classes[index] or index in selected or not identities.difference(seen):
                continue
            selected[index] = None
            seen.update(identities)
            extra += 1
    for index in order:
        if len(selected) == count:
            break
        selected[index] = None
    return list(selected)


def write_feeds(dataset, folder, split, count, parity_count, seed, *, excluded_sequence=None):
    folder.mkdir()
    keys = track_keys(dataset)
    indices = choose_frames(dataset, keys, count, seed, excluded_sequence=excluded_sequence)
    samples, parity = [], []
    for position, index in enumerate(indices):
        images, _, token = dataset[index]
        bgr = canonical_bgr(images).numpy()
        filename = f'{position:04d}.npz'
        path = folder / filename
        np.savez(path, **{name: bgr[i:i+1] for i, name in enumerate(INPUT_NAMES)})
        row = dict(file=filename, token=token, sha256=sha256(path))
        if split == 'val':
            row.update(boxes=dataset.boxes[index].tolist(), track_keys=keys[index])
        samples.append(row)
        if position < parity_count:
            parity.append((images[None], path))
    (folder / 'manifest.json').write_text(json.dumps(dict(split=split, seed=seed, samples=samples),
                                                     indent=2, allow_nan=False) + '\n')
    return parity


def finalize_graph(path, cfg):
    """Give the SDK constant initializers and static Resize ROI values."""
    model = onnx.load(str(path))
    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    nodes = []
    for node in model.graph.node:
        if node.op_type == 'Constant':
            n = next(attribute.t for attribute in node.attribute if attribute.name == 'value')
            constants[node.output[0]] = numpy_helper.to_array(n)
        elif node.op_type == 'Identity' and node.input[0] in constants:
            constants[node.output[0]] = constants[node.input[0]]
        else:
            if node.op_type == 'Resize':
                name = node.name + '_static_roi'
                constants[name] = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
                node.input[1] = name
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    used = {name for node in nodes for name in node.input}
    model.graph.initializer.extend(numpy_helper.from_array(value, name)
                                   for name, value in constants.items() if name in used)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    output_shape = lambda value: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
    if [(out.name, output_shape(out)) for out in model.graph.output] != [
            (name, [1, channels, cfg.bev_height, cfg.bev_width]) for name, channels in OUTPUT_CHANNELS.items()]:
        raise ValueError('Unexpected static near24 output bindings')
    seed_shape = (1, 4, cfg.bev_height, cfg.bev_width)
    protected = [node.output[0] for node in nodes if node.op_type == 'Add' and node.name.startswith('/lift/')
                 and any(name in constants and constants[name].shape == seed_shape for name in node.input)]
    gather = [node for node in nodes if node.op_type == 'Gather']
    if (len(protected) != 12 or len(gather) != 12 or
            any(node.input[1] not in constants or constants[node.input[1]].ndim != 1 for node in gather)):
        raise ValueError('Expected 12 packed constant Gathers and 12 precision-protected lift seeds')
    if {node.op_type for node in nodes}.intersection({'GridSample', 'Shape', 'Loop', 'NonZero'}):
        raise ValueError('Dynamic or reference-only operation in static TIDL export')
    precision = {}
    for name in ('shared', 'heading_features'):
        clip = [node.output[0] for node in nodes if node.name.startswith('/head/' + name + '/') and node.op_type == 'Clip']
        if not clip:
            raise ValueError(f'Missing {name} activation in the heading precision ablation')
        precision[name] = clip[-1]
    onnx.save(model, str(path))
    return dict(file=path.name, model_sha256=sha256(path), nodes=len(nodes),
                operators=sorted({node.op_type for node in nodes})), protected, precision


def check_parity(path, model, packed, examples):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    errors = {}
    for split, pairs in examples.items():
        for images, input_path in pairs:
            with np.load(input_path) as feed:
                data = {name: feed[name] for name in INPUT_NAMES}
            with torch.inference_mode():
                reference = model(images)
                packed_outputs = packed(*(torch.from_numpy(data[name]) for name in INPUT_NAMES))
            actual = session.run(list(OUTPUT_CHANNELS), data)
            tensors = {}
            for name, ref, lowered, output in zip(OUTPUT_CHANNELS, reference, packed_outputs, actual):
                torch.testing.assert_close(lowered, ref, atol=5.e-4, rtol=5.e-4)
                np.testing.assert_allclose(output, lowered.numpy(), atol=5.e-4, rtol=5.e-4)
                tensors[name] = dict(reference_to_packed=float((ref-lowered).abs().max()),
                                     packed_to_onnx=float(np.max(np.abs(output-lowered.numpy()))))
            errors[f'{split}/{input_path.name}'] = tensors
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_args = parser.add_mutually_exclusive_group(required=True)
    model_args.add_argument('--checkpoint', type=Path)
    model_args.add_argument('--probe-backbone', choices=BACKBONES, help='Build exact topology for pretraining compile smoke')
    parser.add_argument('--allow-smoke-checkpoint', action='store_true')
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument('--probe-camera-heading', action='store_true',
                        help='Export an untrained per-camera heading path on the fixed checkpoint')
    probes.add_argument('--probe-lift-variant', choices=LIFT_VARIANTS[1:],
                        help='Export an untrained lift variant on the fixed checkpoint')
    parser.add_argument('--backbone-weights', type=Path, help='Optional local weights for a topology probe')
    parser.add_argument('--resolution', type=float, choices=(.20, .25), help='Topology probe only')
    for name in ('root', 'train-ann', 'val-ann', 'source-calibration', 'canonical-calibration', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--calibration-frames', type=int, default=32)
    parser.add_argument('--holdout-frames', type=int, default=16)
    parser.add_argument('--parity-frames-per-split', type=int, default=2)
    parser.add_argument('--seed', type=int, default=3407)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new export directory')
    if args.probe_camera_heading and args.checkpoint is None:
        parser.error('The camera-heading probe requires the trained reference checkpoint')
    if args.probe_lift_variant and args.checkpoint is None:
        parser.error('A lift variant probe requires the trained reference checkpoint')
    if not 1 <= args.parity_frames_per_split <= min(args.calibration_frames, args.holdout_frames):
        parser.error('Require FP32 parity feeds from both TRAIN and VAL')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.checkpoint:
        if args.backbone_weights or args.resolution:
            parser.error('Checkpoint already supplies model and resolution')
        model, state = load_checkpoint(args.checkpoint, args.canonical_calibration, args.allow_smoke_checkpoint)
        if args.probe_lift_variant:
            if model.lift_variant != 'fixed':
                parser.error('Initialize a lift probe from the fixed-lift checkpoint')
            model = Near24Network(model.cfg, args.canonical_calibration, lift_variant=args.probe_lift_variant)
            if state['architecture'] == CAMERA_FRONT_ARCHITECTURE:
                model.head.enable_camera_heading_probe(args.seed, zero_new=True)
            model.load_fixed_lift_weights(state['model'])
            with torch.no_grad():
                layer = model.depth_gate if model.depth_gate is not None else model.image_encoder.fine_adapter
                layer.weight.normal_(std=.01)
            model.eval()
    else:
        model = Near24Network(Near24Config(backbone=args.probe_backbone, bev_resolution=args.resolution or .2),
                              args.canonical_calibration, args.backbone_weights).eval()
        state = None
    options = dict(root=args.root, calibration=args.source_calibration, canonical_calibration=args.canonical_calibration,
                   cfg=model.cfg, strict_size=False)
    train_ann = args.train_ann.resolve() if args.train_ann.is_file() else args.train_ann
    val_ann = args.val_ann.resolve() if args.val_ann.is_file() else args.val_ann
    train = RosaCombinedDataset(ann_file=train_ann, **options)
    val = RosaCombinedDataset(ann_file=val_ann, **options)
    tokens = {}
    for split, dataset in (('train', train), ('val', val)):
        tokens[split] = {str(row['token']) for row in dataset.rows}
        if len(tokens[split]) != len(dataset) or any(r['metainfo'].get('temporal_split') != split for r in dataset.rows):
            raise ValueError(f'Unexpected tokens or split attributes for {split}')
    if tokens['train'] & tokens['val']:
        raise ValueError('TRAIN calibration and VAL holdout overlap')
    provenance = dict(
        source_calibration_sha256=sha256(args.source_calibration),
        canonical_calibration_sha256=sha256(args.canonical_calibration),
        train_annotations_sha256=sha256(train.annotation_path),
        val_annotations_sha256=sha256(val.annotation_path),
    )
    if state and any(state['provenance'][name] != digest for name, digest in provenance.items()):
        raise ValueError('Calibration or dataset identity differs from the training checkpoint')
    # The exported lift is fixed to one rig. Choose calibration images from
    # that rig even when the checkpoint trained on an alternate lift as well.
    extension = state.get('schedule', {}).get('training_extension') if state else None
    alternate_sequence = extension['sequence'] if extension else None
    args.output.mkdir(parents=True)
    pairs = {
        'train': write_feeds(train, args.output / 'calibration', 'train', args.calibration_frames,
                             args.parity_frames_per_split, args.seed, excluded_sequence=alternate_sequence),
        'val': write_feeds(val, args.output / 'holdout', 'val', args.holdout_frames,
                           args.parity_frames_per_split, args.seed + 1),
    }
    graph = args.output / 'network.onnx'
    if args.probe_camera_heading:
        if state['architecture'] != ARCHITECTURE:
            parser.error('Use the original heading topology for the camera-heading probe')
        with torch.inference_mode():
            original = model(pairs['val'][0][0])
        model.head.enable_camera_heading_probe(args.seed)
        with torch.inference_mode():
            prototype = model(pairs['val'][0][0])
        for name, before, after in zip(OUTPUT_CHANNELS, original, prototype):
            if name != 'front':
                torch.testing.assert_close(before, after, atol=0, rtol=0)
        if torch.equal(original[6], prototype[6]):
            raise RuntimeError('The new camera path must affect front logits in the preflight graph')
    packed = Near24Export(model, args.canonical_calibration).eval()
    with np.load(pairs['train'][0][1]) as example:
        sample = tuple(torch.from_numpy(example[name]) for name in INPUT_NAMES)
    with torch.no_grad():
        torch.onnx.export(packed, sample, str(graph), input_names=list(INPUT_NAMES),
                          output_names=list(OUTPUT_CHANNELS), opset_version=11)
    graph_info, protected, heading_precision = finalize_graph(graph, model.cfg)
    parity = check_parity(graph, model, packed, pairs)
    metadata = dict(
        contract=CONTRACT, architecture=state['architecture'] if state else ARCHITECTURE, classes=CLASSES, trained=bool(state and not state['partial_smoke_only']),
        config=asdict(model.cfg), checkpoint_sha256=sha256(args.checkpoint) if args.checkpoint else None,
        provenance=provenance, input_names=INPUT_NAMES, input_shape=[1, 3, 640, 800], input_dtype='float32',
        output_names=list(OUTPUT_CHANNELS), output_channels=OUTPUT_CHANNELS, output_semantics=OUTPUT_SEMANTICS,
        output_hw=[model.cfg.bev_height, model.cfg.bev_width], model=graph_info,
        feature16_lift=protected, feature16_heading_ablation=heading_precision,
        calibration_samples=args.calibration_frames, holdout_samples=args.holdout_frames, fp32_parity=parity,
        data_manifests={name: sha256(args.output / name / 'manifest.json') for name in ('calibration', 'holdout')},
        board_executed=False, detection_accuracy_qualified=False,
    )
    if model.lift_variant != 'fixed':
        metadata['lift_variant'] = model.lift_variant
    if args.probe_lift_variant:
        metadata.update(trained=False, topology_probe=model.lift_variant)
    if args.probe_camera_heading:
        metadata.update(trained=False, architecture=CAMERA_FRONT_ARCHITECTURE, topology_probe='camera_heading_body_plane_v1',
                        reference_nonfront_fp32_identical=True)
    (args.output / 'export_report.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Exported {model.cfg.backbone}, {model.cfg.bev_height}×{model.cfg.bev_width}, '
          f'{graph_info["nodes"]} ONNX nodes. FP32 parity passed on {len(parity)} frames.')


if __name__ == '__main__':
    main()
