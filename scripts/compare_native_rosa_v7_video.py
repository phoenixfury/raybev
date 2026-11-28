#!/usr/bin/env python3
"""GPU inference and side-by-side videos: complete VAL and random 10% TRAIN.

Only new comparison artifacts are written. Native images, labels and weights
are unchanged. Both visualizations use recorded native camera extrinsics and
the same BASELINK boxes/point cloud. TRAIN sample gaps are explicitly labeled.
"""
import argparse
import copy
import gc
import json
import math
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PROJECT = REPO / 'projects/raybev_lite'
sys.path[:0] = [str(PROJECT / 'scripts'), str(PROJECT), str(REPO / 'projects/ROSA'),
               str(REPO / 'projects/ROSA/tools'), str(REPO)]
os.environ.setdefault('FISHEYE3DOD_OFFICIAL_ROOT', str(REPO / 'projects/Fisheye3DOD'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
for key, value in [('float', float), ('int', int), ('bool', bool)]:
    if key not in np.__dict__:
        setattr(np, key, value)
import cv2
import torch
from torch.utils.data import DataLoader
from mmengine.config import Config
from raybev.config import CLASSES
from raybev.geometry import load_cameras
from raybev.rosa_dataset import RosaCombinedDataset, collate_samples, camera_entry
from raybev.sparse_model import decode_sparse
from raybev.sparse_training import sparse_annotation_sha256
from infer_yolo_rosa_sparse import load_model
from infer_validation_video import point_cloud_sources, point_cloud_path
from compare_validation_rosa import (
    sha, dump, as_rosa_array, cloud, bev_base, draw_bev, draw_camera,
    text, frame_counts, video_writer, CAMERA_ORDER, CAMERA_KEYS, COLORS)


def dataset(args, annotation, cfg, state):
    return RosaCombinedDataset(args.root, annotation, cfg=cfg,
        box_frame=state['box_frame'], calibration=args.calibration,
        z_reference=state['z_reference'], strict_size=False,
        expected_size=(cfg.image_width,cfg.image_height),
        native_image_sizes={c.name:(c.width,c.height) for c in load_cameras(args.calibration)})


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    source = {}
    for split in ('val', 'train'):
        with (args.annotations / ('fisheye3dod_infos_' + split + '.pkl')).open('rb') as stream:
            source[split] = pickle.load(stream)
    selected = sorted(np.random.RandomState(args.seed).choice(len(source['train']['data_list']),
        size=math.ceil(.1 * len(source['train']['data_list'])), replace=False).tolist())
    rows = source['val']['data_list'] + [source['train']['data_list'][i] for i in selected]
    identity = dict(ray_sha256=sha(args.ray), rosa_sha256=sha(args.rosa),
        calibration_sha256=sha(args.calibration), seed=args.seed,
        val_sha256=sha(args.annotations/'fisheye3dod_infos_val.pkl'),
        train_sha256=sha(args.annotations/'fisheye3dod_infos_train.pkl'),
        validation_frames=len(source['val']['data_list']), training_frames=len(selected),
        training_indices=selected, tokens=[str(r['token']) for r in rows],
        fps=args.fps, display_score=args.score,
        description='Complete VAL followed by seeded random ceil(10% TRAIN); native images; GPU AMP; original model decoders')
    path = args.output/'inputs.json'
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError('Output belongs to different inputs/settings')
    dump(path, identity)
    union = args.output/'selected.pkl'
    if not union.exists():
        with union.open('wb') as stream:
            pickle.dump(dict(metainfo=source['val']['metainfo'], data_list=rows),stream,protocol=4)
    else:
        with union.open('rb') as stream:
            old = pickle.load(stream)
        if [str(r['token']) for r in old['data_list']] != identity['tokens']:
            raise ValueError('Selected token order changed')
    return union, identity


def ray_infer(args, union):
    destination=args.output/'ray_predictions.json'
    model,state=load_model(args.ray,args.calibration,'cuda')
    if state.get('lidar_calibration_sha256') != sha(args.calibration):
        raise ValueError('RayBEV LiDAR calibration mismatch')
    for split in ('train','val'):
        source=dataset(args,args.annotations/('fisheye3dod_infos_'+split+'.pkl'),model.cfg,state)
        if sparse_annotation_sha256(source)!=state['semantic_annotation_sha256'][split]:
            raise ValueError('RayBEV source annotation mismatch: '+split)
    data=dataset(args,union,model.cfg,state)
    if not destination.exists():
        predictions=[]
        with torch.inference_mode():
            for images,_,tokens in DataLoader(data,batch_size=1,num_workers=2,collate_fn=collate_samples):
                with torch.autocast('cuda'):
                    out=model(images.cuda(non_blocking=True))
                values=decode_sparse(out,model.cfg,.01)
                predictions.extend(dict(token=str(t),detections=v.cpu().float().tolist()) for t,v in zip(tokens,values))
                if len(predictions)%50==0:print('RayBEV',len(predictions),'/',len(data),flush=True)
        dump(destination,dict(checkpoint_sha256=sha(args.ray),frames=predictions))
    cfg=model.cfg
    del model,state,source
    gc.collect();torch.cuda.empty_cache()
    return data,cfg


def rosa_infer(args,union):
    directory=args.output/'rosa'
    directory.mkdir(exist_ok=True)
    if (directory/'predictions.json').exists():return
    from mmengine.runner import Runner
    from infer_fisheye_checkpoints import export_portable_json
    c=Config.fromfile(str(REPO/'projects/ROSA/configs/fisheye3dod/rosa_vov99_manual_review_v7_24e.py'))
    c.test_dataloader.batch_size=1;c.test_dataloader.num_workers=2
    c.test_dataloader.dataset.update(ann_file=str(union),data_root=str(args.root),test_mode=True,load_eval_anns=False)
    c.test_dataloader.dataset.pipeline[0].calibration=str(args.calibration)
    c.model.img_backbone.init_cfg=None
    c.load_from=None;c.resume=False;c.launcher='none';c.work_dir=str(directory/'work')
    c.train_dataloader=None;c.train_cfg=None;c.optim_wrapper=None;c.param_scheduler=None
    c.val_dataloader=None;c.val_cfg=None;c.val_evaluator=None;c.custom_hooks=[]
    c.default_hooks.checkpoint=None;c.default_hooks.logger.interval=50
    c.test_evaluator=dict(type='DumpResults',out_file_path=str(directory/'predictions.pkl'))
    c.dump(str(directory/'resolved_inference_config.py'))
    runner=Runner.from_cfg(c)
    checkpoint=torch.load(args.rosa,map_location='cpu',weights_only=False)
    runner.model.load_state_dict(checkpoint['state_dict'],strict=True)
    del checkpoint;gc.collect()
    runner.model.head.instance_bank.reset()
    with torch.inference_mode(),torch.autocast('cuda'):
        runner.test()
    del runner;gc.collect();torch.cuda.empty_cache()
    export_portable_json(directory/'predictions.pkl',directory/'predictions.json',args.rosa,.01)


def render(args,data,cfg,identity):
    ray=json.loads((args.output/'ray_predictions.json').read_text())
    rosa=json.loads((args.output/'rosa/predictions.json').read_text())
    if rosa['box_origin']!='gravity_center':raise ValueError('ROSA box origin mismatch')
    rp={str(r['token']):np.asarray(r['detections'],np.float32).reshape(-1,9) for r in ray['frames']}
    sp={str(r['token']):as_rosa_array(r,cfg,data.T_base_clidar) for r in rosa['frames']}
    if set(rp)!=set(identity['tokens']) or set(sp)!=set(identity['tokens']):raise ValueError('Inference token coverage differs')
    sources=point_cloud_sources(args.root)
    cameras={c.name:c for c in load_cameras(args.calibration)}
    offset=identity['validation_frames']
    completed={}
    for label,start,end in [('validation',0,offset),('training_random10pct',offset,len(data))]:
        dest=args.output/(label+'_raybev_vs_rosa.mp4')
        if dest.exists():
            completed[label]=str(dest);continue
        partial=dest.with_name(dest.stem+'.partial.mp4')
        process=video_writer(partial,args.fps)
        previous=None;count=0
        try:
            for i in range(start,end):
                row=data.rows[i];meta=row['metainfo'];token=str(row['token']);gt=data.boxes[i].numpy()
                points=cloud(point_cloud_path(args.root,sources,row)).copy()
                if data.T_base_clidar is not None:
                    t=data.T_base_clidar;points[:,:3]=points[:,:3]@t[:3,:3].T+t[:3,3]
                base=bev_base(points);images={};projection={}
                for name in CAMERA_ORDER:
                    info=camera_entry(row['cam_info']['cam_fisheye'],name)
                    images[name]=cv2.imread(str(args.root/info['cam_path']))
                    if images[name] is None:raise FileNotFoundError(str(info['cam_path']))
                    t=np.asarray(info['lidar2cam'])
                    if data.T_base_clidar is not None:t=t@np.linalg.inv(data.T_base_clidar)
                    projection[name]=replace(cameras[name],T_base_cam=np.linalg.inv(t))
                canvas=np.full((900,2560,3),15,np.uint8)
                scene=str(meta['scene_name']);cut=scene!=previous;previous=scene
                heading=('VALIDATION' if label=='validation' else 'TRAIN RANDOM 10% | SAMPLED FRAMES: TIME GAPS')
                text(canvas,f'{heading} | {i-start+1}/{end-start} | {meta["sequence_id"]} | {token}'+(' | SCENE CUT' if cut else ''),(18,28),.6)
                for side,(ps,title) in enumerate([(rp[token],'RayBEV V10 medium v7 | epoch 18'),(sp[token],'ROSA VoV99 native resize | epoch 7')]):
                    ps=ps[ps[:,8]>=args.score];x=side*1280
                    text(canvas,title,(x+20,68),.85,thickness=2)
                    text(canvas,f'Score >= {args.score:.2f} | 4 native fisheyes + LiDAR | white dashed = GT',(x+20,100),.55)
                    canvas[140:780,x:x+640]=draw_bev(base,gt,ps)
                    for ci,name in enumerate(CAMERA_ORDER):
                        image=draw_camera(images[name].copy(),projection[name],gt,ps)
                        image=cv2.resize(image,(320,256),interpolation=cv2.INTER_AREA)
                        left=x+640+(ci%2)*320;top=150+(ci//2)*276
                        canvas[top:top+256,left:left+320]=image
                        text(canvas,name,(left+8,top+20),.55,thickness=2)
                    text(canvas,frame_counts(ps,gt),(x+20,815),.65)
                    text(canvas,'BASELINK BEV +/-48m | identical GT, cloud, camera projection',(x+20,847),.5)
                    for ci,name in enumerate(CLASSES):text(canvas,name,(x+15+ci*170,880),.5,COLORS[ci],2)
                cv2.line(canvas,(1280,40),(1280,900),(100,100,100),2)
                process.stdin.write(canvas.tobytes());count+=1
                if count in (1,100):cv2.imwrite(str(args.output/(label+f'_preview_{count}.jpg')),canvas)
                if count%50==0:print('Render',label,count,'/',end-start,flush=True)
        finally:
            process.stdin.close();code=process.wait()
        if code or count!=end-start:raise RuntimeError('Incomplete video '+label)
        partial.replace(dest);completed[label]=str(dest)
    probes={}
    for label,path in completed.items():
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=width,height,nb_read_frames,r_frame_rate,duration','-of','json',path],text=True))['streams'][0]
        expected=identity['validation_frames' if label=='validation' else 'training_frames']
        if int(probe['nb_read_frames'])!=expected:raise ValueError('Encoded frame count mismatch')
        probes[label]=dict(path=path,sha256=sha(path),probe=probe)
    dump(args.output/'complete.json',dict(inputs=identity,videos=probes))
    print('COMPLETE',json.dumps(probes),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=REPO/'data/Custom/combined_bags_camera_ray_dedup_v2')
    p.add_argument('--annotations',type=Path,default=PROJECT/'datasets/combined_bags_camera_ray_manual_review_v7')
    p.add_argument('--calibration',type=Path,default=PROJECT/'configs/calibration_baselink.json')
    p.add_argument('--ray',type=Path,default=PROJECT/'work_dirs/raybev_v10_medium_v7_control/best_map.pt')
    p.add_argument('--rosa',type=Path,default=REPO/'projects/ROSA/work_dirs/rosa_vov99_manual_review_v7_native_resize/best_fisheye_bev_mAP_epoch_7.pth')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=3407)
    p.add_argument('--fps',type=float,default=2.)
    p.add_argument('--score',type=float,default=.1)
    a=p.parse_args();a.output=a.output.resolve()
    if not torch.cuda.is_available():raise RuntimeError('A usable CUDA GPU is required')
    torch.set_num_threads(2);cv2.setNumThreads(1)
    print('GPU:',torch.cuda.get_device_name(),flush=True)
    union,identity=prepare(a)
    data,cfg=ray_infer(a,union)
    rosa_infer(a,union)
    render(a,data,cfg,identity)


if __name__=='__main__':main()
