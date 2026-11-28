#!/usr/bin/env python3
"""Read-only preflight: frozen V7, same control recipe, two shape flags only."""
import hashlib
import json
import os
from pathlib import Path

import torch

PROJECT=Path(__file__).resolve().parents[1]
AUDIT=PROJECT/'analysis/v10_manual_review_v7'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def verify(project=PROJECT,environ=None):
    env=os.environ if environ is None else environ
    audit=Path(env.get('AUDIT_DIR',str(project/'analysis/v10_manual_review_v7')))
    release=Path(env.get('REVIEW_DIR',str(project/'datasets/combined_bags_camera_ray_manual_review_v7')))
    spec=json.loads((project/'analysis/v10_v7_shapes/experiment.json').read_text())
    contract=json.loads((audit/'input_contract.json').read_text())
    for name,expected in contract['files'].items():
        if sha(release/name)!=expected:raise ValueError('Frozen V7 input changed: '+name)
    for name,expected in spec['reference_annotation_hashes'].items():
        if contract['files'][name]!=expected:raise ValueError('Inputs differ from the completed V7 control: '+name)
    if (contract['calibration_sha256']!=spec['calibration_sha256'] or
            sha(project/'configs/calibration_baselink.json')!=spec['calibration_sha256']):
        raise ValueError('Calibration differs from the V7 control')
    if contract['track_class_conflicts'] or contract['geometry_flags']:
        raise ValueError('This experiment expects the frozen zero-flag V7 release; no override is accepted')
    for variable,expected in spec['fixed_environment'].items():
        actual=env.get(variable,str(expected))
        if float(actual)!=float(expected):
            raise ValueError(f'{variable}={actual} changes the controlled recipe; expected {expected}')
    weights=Path(env.get('YOLO26_WEIGHTS',str(project/'../../checkpoints/yolo/yolo26m.pt')))
    if sha(weights)!=spec['backbone_weights_sha256']:
        raise ValueError('Use the same COCO YOLO26-medium initialization as the V7 control, not RayBEV weights')
    initial={name:torch.load(audit/f'{name}_initialization.pt',map_location='cpu',weights_only=False)
             for name in ('control','shapes')}
    a,b=initial['control'],initial['shapes']
    if a['seed']!=3407 or b['seed']!=3407 or contract['seed']!=3407:raise ValueError('Initialization seed changed')
    delta={key:b['cfg'][key] for key in a['cfg'] if a['cfg'][key]!=b['cfg'][key]}
    if delta!={'shape_balanced_anchors':True,'shape_balanced_proposals':True}:
        raise ValueError('Initialization config differs in more than the two shape flags: '+str(delta))
    if not torch.equal(a['anchors'][:,[0,1,6]],b['anchors'][:,[0,1,6]]):
        raise ValueError('Shape hypotheses changed XY anchors or yaw')
    if torch.equal(a['anchors'][:,3:6],b['anchors'][:,3:6]):raise ValueError('Shape sizes were not changed')
    coverage=json.loads((audit/'initialization_audit.json').read_text())['arms']
    car={name:coverage[name]['coverage']['val']['learned_anchors_only']['car/all/2m'] for name in initial}
    if car['control']!=car['shapes']:raise ValueError('Static Car XY coverage differs')
    return dict(status='passed',experiment='raybev_v10_medium_v7_shapes',seed=3407,
        changes=delta,car_static_learned_anchor_2m_coverage=car['control'],
        learned_shape_bins={name:coverage[name]['learned_shape_bins'] for name in initial},
        proposal_shape_bins={name:coverage[name]['proposal_size_shape_bins'] for name in initial},
        note='Initialization caches are audit artifacts. Training refits TRAIN-only anchors; no trained RayBEV checkpoint is loaded.')


if __name__=='__main__':
    try:print(json.dumps(verify(),indent=2))
    except (ValueError,FileNotFoundError,KeyError) as error:raise SystemExit('SHAPES PREFLIGHT FAILED: '+str(error))
