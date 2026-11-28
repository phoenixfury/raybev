"""Shape preflight rejects protocol drift and confirms the actual launch flags."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('verify_shapes',PROJECT/'scripts/verify_v10_v7_shapes.py')
check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)


@pytest.fixture
def prepared(tmp_path):
    project=tmp_path/'project';audit=project/'analysis/v10_manual_review_v7'
    release=project/'datasets/combined_bags_camera_ray_manual_review_v7'
    audit.mkdir(parents=True);release.mkdir(parents=True);(project/'configs').mkdir()
    (project/'analysis/v10_v7_shapes').mkdir()
    calibration=project/'configs/calibration_baselink.json';calibration.write_text('{}')
    weights=tmp_path/'coco.pt';weights.write_bytes(b'test weights')
    hashes={}
    for name in ('fisheye3dod_infos_train.pkl','fisheye3dod_infos_val.pkl','train_yolo_extents_v1.json'):
        path=release/name;path.write_bytes(name.encode());hashes[name]=check.sha(path)
    contract=dict(files=hashes,seed=3407,track_class_conflicts=0,geometry_flags=0,
                  calibration_sha256=check.sha(calibration))
    (audit/'input_contract.json').write_text(json.dumps(contract))
    recipe=dict(reference_annotation_hashes=hashes,calibration_sha256=check.sha(calibration),
        backbone_weights_sha256=check.sha(weights),fixed_environment={'BATCH_SIZE':4,'EPOCHS':64})
    (project/'analysis/v10_v7_shapes/experiment.json').write_text(json.dumps(recipe))
    a=torch.tensor([[1.,2.,1.,4.,2.,2.,0.],[3.,4.,1.,4.,2.,2.,1.]])
    b=a.clone();b[:,3:6]=torch.tensor([10.,2.5,3.]);b[:,2]=1.5
    for name,anchors in [('control',a),('shapes',b)]:
        cfg=dict(shape_balanced_anchors=name=='shapes',shape_balanced_proposals=name=='shapes',channels=96)
        torch.save(dict(seed=3407,cfg=cfg,anchors=anchors),audit/f'{name}_initialization.pt')
    coverage=dict(matched=1,total=2,recall=.5)
    arms={name:dict(learned_shape_bins=[1],proposal_size_shape_bins=[1],
        coverage={'val':{'learned_anchors_only':{'car/all/2m':coverage}}}) for name in ('control','shapes')}
    (audit/'initialization_audit.json').write_text(json.dumps(dict(arms=arms)))
    return project,{'YOLO26_WEIGHTS':str(weights)}


def test_shapes_preflight_preserves_xy_and_only_changes_shapes(prepared):
    project,env=prepared
    assert check.verify(project,env)['status']=='passed'


@pytest.mark.parametrize('failure',['batch','epochs','weights','annotations','config','xy','seed'])
def test_shapes_preflight_rejects_changes_outside_hypotheses(prepared,failure):
    project,env=prepared;audit=project/'analysis/v10_manual_review_v7'
    if failure=='batch':env['BATCH_SIZE']='6'
    elif failure=='epochs':env['EPOCHS']='32'
    elif failure=='weights':Path(env['YOLO26_WEIGHTS']).write_bytes(b'changed')
    elif failure=='annotations':(project/'datasets/combined_bags_camera_ray_manual_review_v7/fisheye3dod_infos_train.pkl').write_bytes(b'changed')
    else:
        path=audit/'shapes_initialization.pt';value=torch.load(path,weights_only=False)
        if failure=='config':value['cfg']['channels']=128
        elif failure=='xy':value['anchors'][0,0]+=1
        else:value['seed']=42
        torch.save(value,path)
    with pytest.raises(ValueError):check.verify(project,env)


def test_shapes_launcher_rejects_extra_loss_flags():
    result=subprocess.run(['bash',str(PROJECT/'scripts/launch_v10_v7_shapes.sh'),'--foreground-balance'],capture_output=True,text=True)
    assert result.returncode!=0 and 'no extra training arguments' in result.stderr


def test_shapes_launcher_never_appends_to_existing_history(tmp_path):
    history=tmp_path/'history.jsonl';history.write_text('existing user run\n')
    env=dict(os.environ,PYTHON='/bin/true',OUT=str(tmp_path))
    result=subprocess.run(['bash',str(PROJECT/'scripts/launch_v10_v7_shapes.sh')],env=env,capture_output=True,text=True)
    assert result.returncode!=0 and 'Refusing to overwrite or append' in result.stderr
    assert history.read_text()=='existing user run\n'
