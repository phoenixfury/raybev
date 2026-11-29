"""Configure the pinned SDK 9.1 lift correction and byte-checked calibration replay."""

import json
import os
from pathlib import Path
import re
import subprocess

LIFT_PROJECTIONS = ['/lift/Conv_output_0'] + [f'/lift/Conv_{i}_output_0' for i in range(4, 48, 4)]


def require_identity_projections(graph):
    import numpy as np
    from onnx import numpy_helper

    nodes = {node.output[0]: node for node in graph.node}
    weights = {tensor.name: tensor for tensor in graph.initializer}
    identity = np.zeros((128, 1, 3, 3), dtype=np.float32)
    identity[:, :, 1, 1] = 1
    for name in LIFT_PROJECTIONS:
        node = nodes.get(name)
        if node is None or node.op_type != 'Conv' or len(node.input) != 2:
            raise ValueError(f'Expected a depthwise identity lift projection at {name}')
        attrs = {attr.name: tuple(attr.ints) if attr.ints else attr.i for attr in node.attribute}
        if (attrs != {'dilations': (1, 1), 'group': 128, 'kernel_shape': (3, 3),
                          'pads': (1, 1, 1, 1), 'strides': (1, 1)} or
                not np.array_equal(numpy_helper.to_array(weights[node.input[1]]), identity)):
            raise ValueError(f'Expected a depthwise identity lift projection at {name}')


def lift_accumulation_features(graph, protected_seeds):
    lift = [node for node in graph.node if node.name.startswith('/lift/')]
    products = [node.output[0] for node in lift if node.op_type == 'Mul']
    views = [node.output[0] for node in lift if node.op_type == 'Conv' and node.input[0] in products]
    plane_sums = [node.output[0] for node in lift
                  if node.op_type == 'Add' and node.output[0] not in protected_seeds]
    if (len(products), len(views), len(plane_sums)) != (12, 12, 9):
        raise ValueError('Expected the three-plane packed lift accumulation')
    return products + views + plane_sums + ['/lift/Concat_output_0']


def lift_weight_features(graph, protected_seeds):
    producers = {node.output[0]: node for node in graph.node}
    constants = {tensor.name for tensor in graph.initializer}
    priors = [name for seed in protected_seeds for name in producers[seed].input if name in constants]
    expansions = [node.output[0] for node in graph.node
                  if node.op_type == 'Conv' and node.input[0] in protected_seeds]
    if len(priors) != 12 or len(expansions) != 12:
        raise ValueError('Expected the twelve packed lift weight maps and expansions')
    return priors + expansions


def lift_range_factors(graph, protected_seeds):
    """Bounds for the weighted lift assuming each source feature has modulus at most one."""
    import numpy as np
    from onnx import numpy_helper

    lift = [node for node in graph.node if node.name.startswith('/lift/')]
    producers = {node.output[0]: node for node in lift}
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    targets = set(lift_accumulation_features(graph, protected_seeds))
    weights, sums, bounds = {}, {}, {}
    for node in lift:
        name = node.output[0]
        if name not in targets:
            continue
        if node.op_type == 'Mul':
            seed = producers[producers[node.input[1]].input[0]]
            constant, = (initializers[value] for value in seed.input if value in initializers)
            coeff = numpy_helper.to_array(constant)
            if (coeff.ndim != 4 or coeff.shape[:2] != (1, 4) or
                    not np.isfinite(coeff).all() or np.any(coeff < 0)):
                raise ValueError(f'Invalid nonnegative interpolation coefficients for {name}')
            weights[name] = coeff
            bounds[name] = float(coeff.max())
        elif node.op_type == 'Conv':
            sums[name] = weights[node.input[0]].sum(axis=1)
            bounds[name] = float(sums[name].max())
        elif node.op_type == 'Add':
            sums[name] = sums[node.input[0]] + sums[node.input[1]]
            bounds[name] = float(sums[name].max())
        elif node.op_type == 'Concat':
            planes = [sums[value] for value in node.input if value in sums]
            if len(planes) != 3 or float(sum(planes).max()) > 1.001:
                raise ValueError('Expected normalized interpolation across the three lift planes')
            bounds[name] = max(float(plane.max()) for plane in planes)
    if set(bounds) != targets or any(not 0 <= value <= 1.001 for value in bounds.values()):
        raise ValueError('Expected bounded coefficients for every lift accumulation tensor')
    return bounds


def compiler_environment(args, scratch, replay, lift_bounds):
    env = os.environ.copy()
    if not (args.preserve_lift_projection_scale or args.replay_calibration):
        return env
    sdk = args.sdk_rtos
    includes = ('c7x-mma-tidl/ti_dl/utils/tidlModelImport', 'c7x-mma-tidl/arm-tidl/rt/inc',
                'ivision', 'ivision/ti/xdais')
    hook = scratch / 'near24_calibration.so'
    source = Path(__file__).with_name('tidl91_near24_calibration.cpp')
    subprocess.run(['g++', '-std=c++17', '-O2', '-shared', '-fPIC', '-mtls-dialect=gnu', '-DSOC_J784S4',
                    *(f'-I{sdk / path}' for path in includes), str(source), '-ldl', '-o', str(hook)],
                   check=True)
    preload = env.get('LD_PRELOAD')
    env['LD_PRELOAD'] = f'{hook}:{preload}' if preload else str(hook)
    env['RAYBEV_NEAR24_IMPORTER'] = str(Path(env['TIDL_TOOLS_PATH']).resolve() / 'tidl_model_import_onnx.so')
    if args.preserve_lift_projection_scale:
        env['RAYBEV_NEAR24_PRESERVE_PROJECTION_SCALE'] = '1'
    if lift_bounds:
        env['RAYBEV_NEAR24_LIFT_RANGE_FACTORS'] = ' '.join(
            f'{name} {factor:.9g}' for name, factor in lift_bounds.items())
    if replay:
        raw, frames = replay
        env['RAYBEV_NEAR24_REPLAY_FRAMES'] = str(frames)
        env['RAYBEV_NEAR24_REPLAY_RAW'] = str(raw.resolve())
    return env


def verify_replay(compiled, metadata, samples, checked_feed, export):
    original = json.loads((compiled / 'compile_report.json').read_text())
    if (not original['single_graph_pass'] or original['model_sha256'] != metadata['model']['model_sha256'] or
            original['checkpoint_sha256'] != metadata['checkpoint_sha256'] or
            original['calibration_tokens'] != [row['token'] for row in samples] or len(samples) < 2):
        raise ValueError('Calibration replay requires the same model and all matching training input records')
    artifacts = compiled / 'artifacts'
    binding = (artifacts / 'onnxrtMetaData.txt').read_text()
    orders = re.findall(r'^0:inDataNames=(.*?)$', binding, re.M)
    if len(orders) != 1:
        raise ValueError('Expected a single calibration binding order')
    names = orders[0].split(',')
    paths = list((artifacts / 'tempDir').glob('*_calib_raw_data.bin'))
    if len(paths) != 1 or sorted(names) != sorted(metadata['input_names']):
        raise ValueError('Invalid calibration cache artifacts')
    with paths[0].open('rb') as stream:
        for sample in samples:
            feed = checked_feed(export / 'calibration', sample, metadata)
            for name in names:
                expected = feed[name].astype('<f4', copy=False).tobytes()
                if stream.read(len(expected)) != expected:
                    raise ValueError(f'Calibration cache differs from {sample["file"]} {name}')
        if stream.read(1):
            raise ValueError('Extra data in raw calibration cache')
    return paths[0]
