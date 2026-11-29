#!/usr/bin/env python3
"""Read compiler metadata and check SDK 9.1 layout, precision, and memory gates."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from near24_tidl_calibration import LIFT_PROJECTIONS

def inspect_network(network, sdk):
    includes = [sdk / path for path in ('c7x-mma-tidl/ti_dl/utils/perfsim', 'c7x-mma-tidl/arm-tidl/rt/inc',
                                        'ivision', 'ivision/ti/xdais')]
    source = Path(__file__).with_name('inspect_near24_tidl.cpp')
    with tempfile.TemporaryDirectory(prefix='near24-sdk91-audit-') as temporary:
        binary = Path(temporary) / 'inspect'
        cmd = ['g++', '-std=c++14', '-O2', '-DSOC_J784S4', *(f'-I{path}' for path in includes),
               str(source), '-o', str(binary)]
        subprocess.run(cmd, check=True)
        return json.loads(subprocess.check_output([str(binary), str(network)], text=True))


def audit_copy_shapes(schedule, layers):
    copies = {row['id'] for row in layers if row['plain_copy']}
    pattern = (r'^\s*-+ (\d+)\(\s*\d+,\s*(\d+),[^\n]*?\[(\d+) x (\d+) x\s*(\d+)\] => '
               r'\[(\d+) x (\d+) x\s*(\d+)\] \| DataConvert$')
    checked, invalid = set(), []
    for match in re.finditer(pattern, schedule, re.M):
        unit, layer, ci, wi, hi, co, wo, ho = map(int, match.groups())
        if layer in copies:
            checked.add(layer)
            if (ci, hi, wi) != (co, ho, wo):
                invalid.append(dict(workload=unit, layer=layer, source_chw=[ci, hi, wi], target_chw=[co, ho, wo]))
    return dict(checked=len(checked), without_schedule=sorted(copies-checked), invalid=invalid,
                passed=checked == copies and not invalid)


def audit_elementwise(schedule, by_output, layers):
    blocks = {}
    pattern = r'(?m)^[ \t]*-{5,}\s+\d+\(\s*\d+,\s*(\d+),[^\n]*\| EltWise\s*$'
    for match in re.finditer(pattern, schedule):
        end = schedule.find(' ------------- ', match.end())
        blocks.setdefault(int(match[1]), []).append(schedule[match.start():end if end != -1 else None])
    checked, mismatches = 0, []
    for row in layers:
        if row['type'] != 5 or len(row['inputs']) != 2:
            continue
        left, right = (by_output[index] for index in row['inputs'])
        if left['dims'] != right['dims'] or left['dims'] != row['dims']:
            continue
        checked += 1
        workloads = blocks.get(row['id'], [])
        issue = None
        if len(workloads) != 1:
            issue = f'Expected one EltWise schedule, found {len(workloads)}'
        else:
            source_lines = re.findall(r'(?m)^[ \t]*FM_FULL.*?FM_IN_PART[^\n]*\n[ \t]*Src_Flow[^\n]*', workloads[0])
            if len(source_lines) != 2:
                issue = f'Expected two source transfers, found {len(source_lines)}'
            elif left['pad'] != right['pad'] or left['pitch'][-1] != right['pitch'][-1]:
                issue = 'Asymmetric padding or line pitch'
            else:
                for source, producer in zip(source_lines, (left, right)):
                    desc = re.search(r'FM_FULL.*?\]:\s+\w+\(\s*\d+\),\s*(\d+),\s*\d+,\s*\d+,\s*\d+,'
                                     r'\[\s*(-?\d+),\s*-?\d+\]', source)
                    flow = re.search(r'\*\*\*\[\s*(\d+),\s*\d+,\s*\d+,\s*\d+\]\s*\[\s*(\d+),', source.splitlines()[-1])
                    if not desc or not flow:
                        issue = 'Cannot read source transfer'
                        break
                    pitch, offset = map(int, desc.groups())
                    length, stride = map(int, flow.groups())
                    expected = producer['pad'][0]*producer['pitch'][-1]+producer['pad'][1]
                    if (offset != expected or pitch != producer['pitch'][-2] or stride != pitch or
                            offset < 0 or offset + length > pitch):
                        issue = 'Scheduled source offset, pitch, or span differs from producer layout'
                        break
        if issue:
            mismatches.append(dict(layer=row['id'], inputs=row['inputs'], issue=issue))
    return dict(checked=checked, mismatches=mismatches, passed=not mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('compiled', 'sdk-rtos', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scratch-limit-mib', type=int, default=128)
    args = parser.parse_args()
    if args.output.exists() or args.scratch_limit_mib < 1:
        parser.error('Choose a new report path and a positive scratch limit')
    compiled = json.loads((args.compiled / 'compile_report.json').read_text())
    if not compiled['single_graph_pass'] or compiled['subgraphs'] != 1:
        raise ValueError('Require one fully offloaded graph')
    artifacts = args.compiled / 'artifacts'
    network = artifacts / compiled['network']
    digest = hashlib.sha256(network.read_bytes()).hexdigest()
    if digest != compiled['network_sha256']:
        raise ValueError('Compiled network hash mismatch')
    metadata = inspect_network(network, args.sdk_rtos)
    layers = metadata.pop('layers')
    by_output = {}
    for row in layers:
        if row['type'] != 0 or row['output'] not in by_output:
            by_output[row['output']] = row
    mismatched_ids = [row['id'] for row in layers if row['type'] != 0 and row['id'] != row['output']]
    signed_clip = [row['id'] for row in layers if row['nonnegative_clip'] and row['element_type'] not in (0, 2, 4, 6, 7)]
    gather_types = [by_output[row['inputs'][0]]['element_type'] for row in layers if row['type'] == 40]
    layer_info = (artifacts / 'tempDir' / (network.name + '.layer_info.txt')).read_text()
    data_ids = {}
    for line in layer_info.splitlines():
        columns = line.split(maxsplit=2)
        if len(columns) == 3 and columns[0].isdigit() and columns[1].isdigit():
            data_ids[columns[2].strip()] = int(columns[1])
    promoted = compiled['provider_options']['advanced_options:output_feature_16bit_names_list'].split(',')
    # DataConvert exposes float bindings with the original output names. The
    # quantized producers for those bindings carry the SDK's _netFormat suffix.
    promoted_types = {
        name: by_output.get(data_ids.get(name + '_netFormat', data_ids.get(name)), {}).get('element_type')
        for name in promoted
    }
    schedule = (artifacts / 'tempDir' / network.stem / 'wlinfolog_0.txt').read_text()
    layout = audit_elementwise(schedule, by_output, layers)
    copies = audit_copy_shapes(schedule, layers)
    scratch = max(core['scratch'] for core in metadata['cores'])
    checks = dict(layer_data_ids=not mismatched_ids, nonnegative_fused_clip=not signed_clip,
                  signed_int8_gather_inputs=gather_types == [1]*12,
                  promoted_16bit_tensors=len(promoted_types) >= 12 and all(
                      typ in (2, 3) for typ in promoted_types.values()),
                  elementwise_layout=layout['passed'], copy_shapes=copies['passed'],
                  scratch_limit=0 < scratch + 128 <= args.scratch_limit_mib*1024*1024)
    result = dict(network_sha256=digest, model_sha256=compiled['model_sha256'], **metadata,
                  checks=checks, scratch_with_alignment_bytes=scratch+128, signed_clip_layers=signed_clip,
                  layer_data_id_mismatches=mismatched_ids, gather_source_types=gather_types,
                  promoted_tensor_types=promoted_types,
                  elementwise=layout, copies=copies, static_pass=all(checks.values()), board_executed=False)
    projection_scales = {}
    if 'scale_preserved_lift_projections' in compiled:
        for name in compiled['scale_preserved_lift_projections']:
            projection = by_output.get(data_ids.get(name), {})
            inputs = projection.get('inputs', [])
            source = by_output.get(inputs[0], {}) if len(inputs) == 1 else {}
            in_scale, out_scale = source.get('scale', 0.), projection.get('scale', 0.)
            output_type = projection.get('element_type')
            ratio = out_scale / in_scale if in_scale > 0 else 0.
            exponent = round(math.log2(ratio)) if ratio > 0 else -1
            same_scale = output_type == 1 and math.isclose(ratio, 1., rel_tol=1e-5)
            widened = (output_type == 3 and 0 <= exponent <= 8 and
                       math.isclose(ratio, 2.**exponent, rel_tol=1e-5))
            passed = (source.get('element_type') == 1 and
                      source.get('zero_point') == projection.get('zero_point') == 0 and
                      (same_scale or widened))
            projection_scales[name] = dict(input_scale=in_scale, output_scale=out_scale,
                                           output_type=output_type, passed=passed)
        checks['lift_identity_scales'] = (set(projection_scales) == set(LIFT_PROJECTIONS) and
                                          all(row['passed'] for row in projection_scales.values()))
        result['lift_projection_scales'] = projection_scales
        result['static_pass'] = all(checks.values())
    if 'bounded_lift_accumulation' in compiled:
        source_max = max((128. / row['input_scale'] for row in projection_scales.values()
                          if row['input_scale'] > 0), default=0.)
        ranges = {}
        for name, factor in compiled['bounded_lift_accumulation'].items():
            layer = by_output.get(data_ids.get(name), {})
            scale = layer.get('scale', 0.)
            required = max(1., 1.1 * factor * source_max)
            capacity = 32767. / scale if scale > 0 else 0.
            passed = (source_max > 0 and layer.get('element_type') == 3 and layer.get('zero_point') == 0 and
                      capacity >= .999 * required)
            ranges[name] = dict(required=required, capacity=capacity, passed=passed)
        checks['lift_accumulation_ranges'] = len(ranges) == 34 and all(row['passed'] for row in ranges.values())
        result['lift_accumulation_ranges'] = ranges
        result['static_pass'] = all(checks.values())
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(checks, indent=2))
    if not result['static_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
