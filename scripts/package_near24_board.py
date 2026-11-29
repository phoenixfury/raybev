#!/usr/bin/env python3
"""Package the audited one-graph artifact and its held-out inputs for TDA4VH."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from tidl_near24 import checked_feed, export_data, sha256, single_partition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export', 'compiled', 'static-report', 'host-tensors', 'sdk-rtos', 'sdk-linux-lib',
                 'runtime-libs', 'cxx', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--host-task-report', type=Path)
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument('--allow-untrained-probe', action='store_true',
                            help='Explicit pre-training execution test using an audited, host-executed topology')
    diagnostic.add_argument('--benchmark-only', action='store_true',
                            help='Measure a statically audited trained binary with a completed host task report')
    parser.add_argument('--max-samples', type=int)
    args = parser.parse_args()
    if args.output.exists() or args.max_samples is not None and args.max_samples < 1:
        parser.error('Choose a new output directory and a positive sample count')
    metadata, _, manifests = export_data(args.export)
    compiled = json.loads((args.compiled / 'compile_report.json').read_text())
    static = json.loads(args.static_report.read_text())
    tensors = json.loads((args.host_tensors / 'manifest.json').read_text())
    digest = compiled['network_sha256']
    graph = metadata['model']['model_sha256']
    if (not compiled['single_graph_pass'] or compiled['subgraphs'] != 1 or not static['static_pass'] or
            any(report['network_sha256'] != digest or report['model_sha256'] != graph
                for report in (compiled, static, tensors)) or tensors['provenance'] != 'host_tidl'):
        raise ValueError('Require static and host reports for the exact one-graph binary')
    task = None
    if args.allow_untrained_probe:
        if compiled['trained']:
            raise ValueError('Use the normal task preflight for a trained checkpoint')
    else:
        if not compiled['trained'] or args.host_task_report is None:
            raise ValueError('Require a trained checkpoint and host task preflight, or an explicit untrained probe')
        task = json.loads(args.host_task_report.read_text())
        if (task['network_sha256'] != digest or task['model_sha256'] != graph or
                not task['static_pass'] or not task['compiled_trained_checkpoint']):
            raise ValueError('Host task report must match the audited, trained graph')
        if not task['host_preflight_pass'] and not args.benchmark_only:
            raise ValueError('Host task gates failed')
    artifacts = args.compiled / 'artifacts'
    single_partition(artifacts / 'allowedNode.txt', metadata['model']['nodes'])
    network, binding = (artifacts / compiled[field] for field in ('network', 'binding'))
    if sha256(network) != digest or sha256(binding) != compiled['binding_sha256']:
        raise ValueError('Compiled files no longer match the audited graph')
    holdout = {row['file']: row for row in manifests['holdout']['samples']}
    selected = tensors['samples'][:args.max_samples]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Require distinct held-out frames already executed on the host')
    out = args.output
    out.mkdir(parents=True)
    for name in ('inputs', 'lib'):
        (out / name).mkdir()
    for source, name in ((network, 'network.bin'), (binding, 'io.bin'),
                         (artifacts / 'allowedNode.txt', 'allowedNode.txt')):
        shutil.copy2(source, out / name)
    for library in ('libvx_tidl_rt.so*', 'libtivision_apps.so*', 'libti_rpmsg_char.so*'):
        sources = sorted(args.runtime_libs.glob(library))
        if not sources:
            raise FileNotFoundError(f'Missing SDK 9.1 runtime library {library}')
        for source in sources:
            destination = out / 'lib' / source.name
            if source.is_symlink() and source.resolve().name in {path.name for path in sources}:
                destination.symlink_to(source.resolve().name)
            else:
                shutil.copy2(source, destination)
    for name in selected:
        sample = holdout[name]
        data = checked_feed(args.export / 'holdout', sample, metadata)
        folder = out / 'inputs' / Path(name).stem
        folder.mkdir()
        for camera, value in data.items():
            value.astype('<f4').tofile(folder / (camera + '.bin'))
    source = Path(__file__).with_name('run_near24_board.cpp')
    includes = [args.sdk_rtos / path for path in ('c7x-mma-tidl/arm-tidl/rt/inc', 'ivision', 'ivision/ti/xdais')]
    lib = out / 'lib'
    cmd = [str(args.cxx), '-std=c++17', '-O2', '-Wall', '-Wextra', '-DSOC_J784S4',
           '-static-libstdc++', '-static-libgcc', *(f'-I{path}' for path in includes), str(source),
           f'-L{lib}', f'-Wl,-rpath-link,{lib}', f'-Wl,-rpath-link,{args.sdk_linux_lib}', '-Wl,-rpath,$ORIGIN/lib',
           '-lvx_tidl_rt', '-ltivision_apps', '-ldl', '-pthread', '-o', str(out / 'benchmark')]
    subprocess.run(cmd, check=True)
    purpose = ('pretraining_probe' if args.allow_untrained_probe else
               'isolated_runtime_benchmark' if args.benchmark_only else 'board_validation')
    manifest = dict(model_sha256=graph, network_sha256=digest, binding_sha256=compiled['binding_sha256'],
                    backbone=metadata['config']['backbone'], output_hw=metadata['output_hw'],
                    samples=[holdout[name] for name in selected], trained=compiled['trained'],
                    static_audit=static, purpose=purpose,
                    host_preflight_pass=task['host_preflight_pass'] if task else None,
                    board_executed=False, detection_accuracy_qualified=False)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    hw = metadata['output_hw'][0]
    runner = out / 'run_tidl.sh'
    runner.write_text('''#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname "$0")" && pwd)"
sha256sum -c checksums.sha256
export SOC=AM69A LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
OUT=${1:?Supply a new absolute result directory}
CORE=${RAYBEV_CORE:?Supply the free C7x core to test}
case "$OUT" in /*) ;; *) echo "Result path must be absolute" >&2; exit 1 ;; esac
if [ -e "$OUT" ] || [ -e "$OUT.log" ]; then echo "Choose new paths" >&2; exit 1; fi
if ./benchmark network.bin io.bin "$OUT" "$CORE" "${RAYBEV_ITERATIONS:-3}" "${RAYBEV_WARMUP:-1}" BEV_HW inputs/* >"$OUT.log" 2>&1; then
    cat "$OUT.log"
else
    cat "$OUT.log" >&2
    exit 1
fi
if grep -qE 'VX_ZONE_ERROR:[[:space:]]*\[|(^|[[:space:]])ERROR:|NODE_CREATE failed|Graph verify failed' "$OUT.log"; then
    echo "Runtime reported an error. Discard timings." >&2
    exit 1
fi
test -s "$OUT/summary.json"
cat "$OUT/summary.json"
'''.replace('BEV_HW', str(hw)))
    runner.chmod(0o755)
    files = sorted(path for path in out.rglob('*') if path.is_file())
    (out / 'checksums.sha256').write_text(''.join(f'{sha256(path)}  {path.relative_to(out)}\n' for path in files))
    print(f'Staged SDK 9.1 board package for {len(selected)} held-out frames at {out}')


if __name__ == '__main__':
    main()
