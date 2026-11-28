#!/usr/bin/env python3
"""Common-protocol best-checkpoint comparison and token-addressable hard cases.

No labels, weights, or training configurations are modified. 'Shared miss'
means missed by these three selected checkpoints, not by every training epoch.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import csv
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[3]
PROJECT=REPO/'projects/raybev_lite'
sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
import cv2
import numpy as np
import torch
from raybev.config import CLASSES
from raybev.geometry import load_cameras,project_fisheye
from raybev.rosa_dataset import RosaCombinedDataset,load_annotations,camera_entry
from raybev.sparse_config import SparseConfig
from raybev.sparse_training import sparse_annotation_sha256
from raybev.metrics import evaluate_detections
from raybev.sparse_audit import fixed_car_recall,false_positive_audit
from compare_validation_rosa import sha,dump,as_rosa_array,draw_camera,corners,CAMERA_ORDER


def match(ps,gt,floor):
    """Frame-local score-ordered class-aware nearest unmatched GT, distance <2m."""
    result={}
    for pi in np.argsort(-ps[:,8],kind='stable'):
        p=ps[pi]
        if p[8]<floor:continue
        candidates=[i for i,g in enumerate(gt) if g[7]==p[7] and i not in result]
        if not candidates:continue
        distances=np.linalg.norm(gt[candidates,:2]-p[:2],axis=1)
        j=int(np.argmin(distances))
        if distances[j]<2:result[candidates[j]]=int(pi)
    return result


def failure(ps,g):
    near=ps[np.linalg.norm(ps[:,:2]-g[:2],axis=1)<2]
    if len(near):
        best=near[np.argmax(near[:,8])]
        return dict(reason='nearby_wrong_class_or_assignment',winner=CLASSES[int(best[7])],score=float(best[8]))
    same=ps[ps[:,7]==g[7]]
    if len(same):
        d=np.linalg.norm(same[:,:2]-g[:2],axis=1);k=int(np.argmin(d))
        return dict(reason='class_correct_but_displaced' if d[k]<4 else 'no_decoded_detection_within_2m',
                    nearest_same_class_m=float(d[k]),score=float(same[k,8]))
    return dict(reason='no_decoded_detection_for_class')


def plain(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def gallery(args,ds,ps,cases):
    folder=args.output/'hard_images';folder.mkdir(exist_ok=True)
    cameras={c.name:c for c in load_cameras(args.calibration)}
    # Prefer heavy objects and repeated track failures, de-duplicate adjacent IDs.
    ranked=sorted(cases,key=lambda r:(r['class'] in ('truck','van','bus'),r['persistent_at_0_01'],
        r['track_shared_misses'], -r['distance_m']),reverse=True)
    selected=[];tracks=set();class_selected=Counter()
    limits=dict(truck=6,van=4,bus=3,pedestrian=4,car=5,cyclist=2)
    for case in ranked:
        key=(case['bag'],case['track_id'],case['class'])
        if key in tracks or class_selected[case['class']]>=limits[case['class']]:continue
        tracks.add(key);selected.append(case);class_selected[case['class']]+=1
        if len(selected)==24:break
    cards=[]
    for rank,case in enumerate(selected,1):
        i=case['frame_index'];row=ds.rows[i];g=ds.boxes[i].numpy()[case['gt_index']]
        choices=[]
        for name in CAMERA_ORDER:
            info=camera_entry(row['cam_info']['cam_fisheye'],name)
            transform=np.asarray(info['lidar2cam'])
            if ds.T_base_clidar is not None:transform=transform@np.linalg.inv(ds.T_base_clidar)
            cam=replace(cameras[name],T_base_cam=np.linalg.inv(transform))
            pixels,valid,angles=project_fisheye(np.concatenate([corners(g),g[None,:3]]),cam)
            if not valid.any():continue
            uv=pixels[valid];low=np.maximum(uv.min(0),0);high=np.minimum(uv.max(0),[cam.width-1,cam.height-1])
            area=float(np.maximum(high-low,0).prod())
            choices.append((bool(valid[-1]),float(angles[-1]),area,name,cam,low,high,info))
        if not choices:
            case['image_note']='No visible projected corners/center in any native view';continue
        # Large seam-distorted cuboids can have more pixel area than the useful
        # view. Prefer a visible center and the camera nearest its optical axis.
        _,_,area,name,cam,low,high,info=max(choices,key=lambda x:(x[0],-x[1],x[2]))
        image=cv2.imread(str(args.root/info['cam_path']))
        if image is None:raise FileNotFoundError(str(info['cam_path']))
        center,center_valid,_=project_fisheye(g[None,:3],cam)
        def mark_target(value):
            if center_valid[0]:
                point=tuple(np.rint(center[0]).astype(int))
                cv2.drawMarker(value,point,(0,255,255),cv2.MARKER_CROSS,42,3,cv2.LINE_AA)
                cv2.putText(value,'GT TARGET '+case['class']+' track '+case['track_id'],
                    (max(5,point[0]-140),max(30,point[1]-35)),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2,cv2.LINE_AA)
            return value
        extent=np.maximum(high-low,[40,40]);pad=np.maximum(extent*.7,[50,50])
        low=np.maximum(np.floor(low-pad),0).astype(int)
        high=np.minimum(np.ceil(high+pad),[image.shape[1],image.shape[0]]).astype(int)
        canvas=np.full((510,1600,3),22,np.uint8)
        titles=['GT target: '+case['class'],*list(ps)]
        for col,title in enumerate(titles):
            pred=np.empty((0,9),np.float32) if col==0 else ps[title][i]
            pred=pred[pred[:,8]>=.1]
            annotated=mark_target(draw_camera(image.copy(),cam,g[None],pred))
            crop=annotated[low[1]:high[1],low[0]:high[0]]
            h,w=crop.shape[:2];scale=min(390/w,330/h)
            resized=cv2.resize(crop,(max(1,round(w*scale)),max(1,round(h*scale))))
            x=col*400+5+(390-resized.shape[1])//2;y=60+(330-resized.shape[0])//2
            canvas[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
            cv2.putText(canvas,title,(col*400+8,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
            if col:
                description=case['model_failures'][title]
                line=description['reason'].replace('_',' ')
                cv2.putText(canvas,line[:42],(col*400+8,415),cv2.FONT_HERSHEY_SIMPLEX,.43,(220,220,220),1,cv2.LINE_AA)
                if 'winner' in description:
                    cv2.putText(canvas,f'Near GT: {description["winner"]} {description["score"]:.3f}',(col*400+8,443),cv2.FONT_HERSHEY_SIMPLEX,.55,(220,220,220),1,cv2.LINE_AA)
        cv2.putText(canvas,f'#{rank:02} {case["bag"]} | track {case["track_id"]} | {case["distance_m"]:.1f}m | {name}',(10,480),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(canvas,case['token'],(10,502),cv2.FONT_HERSHEY_SIMPLEX,.45,(210,210,210),1,cv2.LINE_AA)
        path=folder/f'{rank:02}_{case["class"]}_{case["bag"]}_track{case["track_id"]}.jpg'
        if not cv2.imwrite(str(path),canvas):raise IOError(str(path))
        context=mark_target(draw_camera(image.copy(),cam,g[None],np.empty((0,9))))
        context=cv2.resize(context,(960,768),interpolation=cv2.INTER_AREA)
        context_path=path.with_name(path.stem+'_context.jpg')
        if not cv2.imwrite(str(context_path),context):raise IOError(str(context_path))
        grid=np.full((1088,1280,3),22,np.uint8)
        cv2.putText(grid,f'GT {case["class"]} | {case["bag"]} | track {case["track_id"]} | {case["distance_m"]:.1f}m',
            (12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2,cv2.LINE_AA)
        for camera_index,camera_name in enumerate(CAMERA_ORDER):
            entry=camera_entry(row['cam_info']['cam_fisheye'],camera_name)
            raw=cv2.imread(str(args.root/entry['cam_path']))
            t=np.asarray(entry['lidar2cam'])
            if ds.T_base_clidar is not None:t=t@np.linalg.inv(ds.T_base_clidar)
            other=replace(cameras[camera_name],T_base_cam=np.linalg.inv(t))
            raw=draw_camera(raw,other,g[None],np.empty((0,9)))
            point,visible,_=project_fisheye(g[None,:3],other)
            if visible[0]:cv2.drawMarker(raw,tuple(np.rint(point[0]).astype(int)),(0,255,255),cv2.MARKER_CROSS,52,4,cv2.LINE_AA)
            panel=cv2.resize(raw,(640,512),interpolation=cv2.INTER_AREA)
            left=(camera_index%2)*640;top=40+(camera_index//2)*524
            grid[top:top+512,left:left+640]=panel
            cv2.putText(grid,camera_name,(left+8,top+24),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2,cv2.LINE_AA)
        grid_path=path.with_name(path.stem+'_four_cameras.jpg')
        if not cv2.imwrite(str(grid_path),grid):raise IOError(str(grid_path))
        case.update(image=str(path.relative_to(args.output)),camera=name,
                    context_image=str(context_path.relative_to(args.output)),
                    four_camera_image=str(grid_path.relative_to(args.output)),
                    native_projected_extent_px=(high-low).tolist(), projected_box_area_native_px=area)
        # A compact index card; detailed evidence stays full-size in the JPG.
        card=cv2.resize(canvas,(800,255),interpolation=cv2.INTER_AREA);cards.append(card)
    for start in range(0,len(cards),6):
        sheet=np.vstack(cards[start:start+6])
        cv2.imwrite(str(args.output/f'hard_cases_sheet_{start//6+1}.jpg'),sheet)
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--root',type=Path,default=REPO/'data/Custom/combined_bags_camera_ray_dedup_v2')
    p.add_argument('--calibration',type=Path,default=PROJECT/'configs/calibration_baselink.json')
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(exist_ok=True,parents=True)
    cache=PROJECT/'analysis/rosa_v7_epoch7_vs_raybev_v10_epoch18_val_train10_seed3407'
    contract=json.loads((cache/'inputs.json').read_text())
    state=torch.load(PROJECT/'work_dirs/raybev_v10_medium_v7_control/best_map.pt',map_location='cpu',weights_only=False)
    cfg=SparseConfig.from_checkpoint(state)
    ann=PROJECT/'datasets/combined_bags_camera_ray_manual_review_v7/fisheye3dod_infos_val.pkl'
    ds=RosaCombinedDataset(a.root,ann,cfg=cfg,box_frame=state['box_frame'],calibration=a.calibration,z_reference=state['z_reference'],strict_size=False)
    if sha(ann)!=contract['val_sha256'] or sha(a.calibration)!=contract['calibration_sha256']:raise ValueError('Source data changed')
    if sparse_annotation_sha256(ds)!=state['semantic_annotation_sha256']['val']:raise ValueError('RayBEV VAL mismatch')
    models={'RayBEV-medium':PROJECT/'work_dirs/raybev_v10_medium_v7_control/best_map.pt',
            'YOLOX-Tiny':REPO/'projects/raybev_yolox/work_dirs/raybev_yolox_tiny_v7_control/best_map.pt',
            'ROSA':REPO/'projects/ROSA/work_dirs/rosa_vov99_manual_review_v7_native_resize/best_fisheye_bev_mAP_epoch_7.pth'}
    digests={k:sha(v) for k,v in models.items()}
    if digests['RayBEV-medium']!=contract['ray_sha256'] or digests['ROSA']!=contract['rosa_sha256']:raise ValueError('Cached checkpoint identity mismatch')
    ray=json.loads((cache/'ray_predictions.json').read_text())
    rosa=json.loads((cache/'rosa/predictions.json').read_text())
    yolo=json.loads((a.output/'yolox_val_predictions.json').read_text())
    if yolo['checkpoint_sha256']!=digests['YOLOX-Tiny'] or yolo['annotation_sha256']!=sha(ann):raise ValueError('YOLOX checkpoint/annotation mismatch')
    token_maps={'RayBEV-medium':{str(r['token']):np.asarray(r['detections'],np.float32).reshape(-1,9) for r in ray['frames']},
        'YOLOX-Tiny':{str(r['token']):np.asarray(r['detections'],np.float32).reshape(-1,9) for r in yolo['frames']},
        'ROSA':{str(r['token']):as_rosa_array(r,cfg,ds.T_base_clidar) for r in rosa['frames']}}
    predictions={name:[mapping[str(r['token'])] for r in ds.rows] for name,mapping in token_maps.items()}
    truth=[g.numpy() for g in ds.boxes]
    training=load_annotations(PROJECT/'datasets/combined_bags_camera_ray_manual_review_v7/fisheye3dod_infos_train.pkl')
    seen=set()
    for row in training['data_list']:
        bag=str(row['metainfo']['sequence_id'])
        for uid in row['annos']['gt_ids']:seen.add((bag,str(uid)))
    report=dict(protocol=dict(frames=len(ds),gt_counts=ds.gt_counts,score_floor=.01,operating_score=.1,
        matching='class-aware greedy XY <2m; BASELINK square +/-48m; same GT/evaluator for all three',
        caveats=['Original model decoders retained; probability thresholds are not calibrated across models',
                 'AMP GPU inference; cached RayBEV/ROSA runs and fresh YOLOX run',
                 'Shared misses refer to three selected checkpoints, NOT every epoch',
                 'TRAIN-seen annotation IDs are not a guarantee of physical identity or independent backgrounds']),
        checkpoint_sha256=digests,models={},consensus={},tracks=[])
    fp_frames={}
    for name,ps in predictions.items():
        print('Common evaluator:',name,flush=True)
        metrics=evaluate_detections(ps,truth,.1)
        fp,fp_frames[name]=false_positive_audit(ps,truth,.1)
        report['models'][name]=dict(metrics=metrics,false_positive_audit=fp,
            at_fixed_car_recall={str(r):fixed_car_recall(ps,truth,r) for r in (.5,.75,.85,.9)},
            seen_unseen={})
    cases=[];shared=Counter();persistent=Counter();total=Counter();frame_records=[];track_stats={}
    for i,(row,gt) in enumerate(zip(ds.rows,truth)):
        bag=str(row['metainfo']['sequence_id']);token=str(row['token'])
        matches={n:match(ps[i],gt,.1) for n,ps in predictions.items()}
        relaxed={n:match(ps[i],gt,.01) for n,ps in predictions.items()}
        frame_shared=[]
        for j,g in enumerate(gt):
            ci=int(g[7]);cls=CLASSES[ci];source_index=int(ds.box_source_indices[i][j])
            uid=str(row['annos']['gt_ids'][source_index]);overlap='seen' if (bag,uid) in seen else 'unseen'
            key=(cls,bag,uid)
            track_stats.setdefault(key,dict(class_name=cls,bag=bag,track_id=uid,overlap=overlap,gt=0,shared_misses=0,
                tp={name:0 for name in predictions}))
            track=track_stats[key];track['gt']+=1;total[cls]+=1
            for name in predictions:
                track['tp'][name]+=int(j in matches[name])
                group=report['models'][name]['seen_unseen'].setdefault(cls+'/'+overlap,dict(gt=0,tp=0))
                group['gt']+=1;group['tp']+=int(j in matches[name])
            if all(j not in found for found in matches.values()):
                low=all(j not in found for found in relaxed.values())
                shared[cls]+=1;persistent[cls]+=int(low);track['shared_misses']+=1
                item=dict(frame_index=i,token=token,bag=bag,track_id=uid,gt_index=j,source_annotation_index=source_index,
                    class_name=cls,**{'class':cls},overlap=overlap,distance_m=float(np.linalg.norm(g[:2])),
                    gt_box=g[:7].tolist(),persistent_at_0_01=low,
                    model_failures={name:failure(ps[i][ps[i][:,8]>=.01],g) for name,ps in predictions.items()})
                cases.append(item);frame_shared.append(j)
        frame_records.append(dict(token=token,bag=bag,frame_index=i,gt=len(gt),shared_misses=len(frame_shared),
            shared_heavy_misses=sum(int(gt[j,7]) in (3,4,5) for j in frame_shared),
            fp={name:len(fp_frames[name][i]) for name in predictions}))
    for name,item in report['models'].items():
        for group in item['seen_unseen'].values():group['recall']=group['tp']/group['gt']
    for case in cases:case['track_shared_misses']=track_stats[(case['class'],case['bag'],case['track_id'])]['shared_misses']
    report['consensus']=dict(shared_misses_at_0_1=dict(shared),shared_misses_even_at_0_01=dict(persistent),
        class_gt=dict(total),frames_with_shared_miss=sum(f['shared_misses']>0 for f in frame_records),
        frames_without_shared_miss=sum(f['shared_misses']==0 for f in frame_records))
    report['tracks']=sorted(track_stats.values(),key=lambda t:(t['class_name'] not in ('truck','van','bus'),-t['shared_misses']))
    report['hard_examples']=gallery(a,ds,predictions,cases)
    for name,ps in predictions.items():
        # This pool-dependent audit separates ranking/geometry from fixed threshold misses.
        report['models'][name]['heading_at_0_1']={}
        for ci,cls in enumerate(CLASSES):
            errors=[];flips=0
            for g,pred in zip(truth,ps):
                for gi,pi in match(pred,g,.1).items():
                    if int(g[gi,7])!=ci:continue
                    delta=abs(float(np.arctan2(np.sin(pred[pi,6]-g[gi,6]),np.cos(pred[pi,6]-g[gi,6]))))
                    errors.append(delta);flips+=int(delta>np.pi/2)
            report['models'][name]['heading_at_0_1'][cls]=dict(matches=len(errors),
                directed_deg=float(np.degrees(np.mean(errors))) if errors else None,
                flips=flips,flip_rate=flips/len(errors) if errors else None)
    dump(a.output/'comparison.json',report)
    dump(a.output/'shared_missed_objects.json',cases)
    dump(a.output/'frame_errors.json',sorted(frame_records,key=lambda f:(f['shared_heavy_misses'],f['shared_misses']),reverse=True))
    with (a.output/'shared_missed_objects.csv').open('w',newline='') as stream:
        keys=['token','bag','track_id','class','source_annotation_index','overlap','distance_m','persistent_at_0_01']
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(cases)
    print('SUMMARY',json.dumps(dict(models={n:dict(mAP=v['metrics']['mAP'],fixed_recall=v['at_fixed_car_recall'])
        for n,v in report['models'].items()},consensus=report['consensus']),default=plain),flush=True)


if __name__=='__main__':main()
