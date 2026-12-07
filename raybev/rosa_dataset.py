"""ROS/Fisheye3DOD combined annotations -> RayBEV training tensors.

Preserves sample tokens, source sequence, and temporal split. Reads the *existing*
ROSA `data_list` layout without rewriting boxes or creating pseudo labels.
"""
from __future__ import annotations
import json
import hashlib
import math
from pathlib import Path
import pickle
import numpy as np
import torch
from PIL import Image,ImageOps
from torch.utils.data import Dataset
from .config import CAMERAS,CLASSES,CLASS_TO_ID,DEFAULT_BOX_FRAME,DEFAULT_CALIBRATION
from .preprocessing import normalize_imagenet,resize_camera_image
from .detection import in_bev_range


class SerializedCameraMetadata:
    """Passive legacy PKL camera state; never used to project OpenCV images."""


def camera_entry(cameras,name):
    """Explicit ROSA-name mapping preserves the calibrated F/R/SL/SR order."""
    aliases={'ARC_F':'fisheye_camera_front','ARC_R':'fisheye_camera_rear',
             'ARC_SL':'fisheye_camera_left','ARC_SR':'fisheye_camera_right'}
    keys=[key for key in (name,aliases[name]) if key in cameras]
    if not keys:raise KeyError('Missing calibrated camera '+name)
    if len(keys)>1 and cameras[keys[0]]['cam_path']!=cameras[keys[1]]['cam_path']:
        raise ValueError('Conflicting camera aliases for '+name)
    return cameras[keys[0]]


class AnnotationUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('ocamcamera','ocamcamera.ocamcamera') and name=='OcamCamera':
            # ROSA PKLs may retain an unused OCam object even for native paths.
            # Reading paths/labels must not require the OCam projection package.
            return SerializedCameraMetadata
        return super().find_class(module,name)


def load_annotations(path):
    # Load trusted locally generated pkl only (Python pickle is executable).
    with Path(path).open('rb') as f:obj=AnnotationUnpickler(f).load()
    if not isinstance(obj,dict) or not isinstance(obj.get('data_list'),list):
        raise ValueError(f'Expected trusted ROSA dict with data_list: {path}')
    return obj


def training_boxes_sha256(dataset):
    """Portable TRAIN-label identity: token + ordered BASELINK boxes, not paths.

    Preserve box order because ties in shared regression cells use that order.
    Ignore pickle protocol, row ordering and camera/source paths across machines.
    """
    digest=hashlib.sha256()
    digest.update(json.dumps([list(CLASSES),dataset.box_frame,dataset.z_reference],separators=(',',':')).encode())
    for i in sorted(range(len(dataset.rows)),key=lambda i:str(dataset.rows[i]['token'])):
        row=[str(dataset.rows[i]['token']),dataset.boxes[i].tolist()]
        digest.update(json.dumps(row,separators=(',',':'),allow_nan=False).encode())
        digest.update(b'\n')
    return digest.hexdigest()


def names_to_ids(names):
    aliases={'vehicle':'car','bicycle':'cyclist','person':'pedestrian',
             'motorbike':'cyclist','construction_vehicle':'van',
             'tram':'bus'}  # Explicit custom taxonomy: rail passenger vehicles are Bus.
    ids=[]
    for x in names:
        name=str(x).strip().lower()
        if name.startswith("b'"):name=name[2:-1]
        name=aliases.get(name,name)
        if name not in CLASS_TO_ID:raise ValueError(f'Unknown class {x!r}. Define explicit label taxonomy, do not guess.')
        ids.append(CLASS_TO_ID[name])
    return np.asarray(ids,dtype=np.int64)


def boxes_to_baselink(boxes,box_frame=DEFAULT_BOX_FRAME,T_base_clidar=None,z_reference='center'):
    """Convert raw centers/headings once; targets and predictions use BASELINK.

    Boxes are upright yaw boxes, so the rotated heading is projected onto XY.
    A bottom-Z input is centered in its source frame before rotating/translating.
    """
    boxes=np.asarray(boxes,dtype=np.float64)
    if boxes.ndim!=2 or boxes.shape[1]<7:raise ValueError(f'Invalid 3D boxes {boxes.shape}')
    boxes=boxes[:,:7].copy()
    if z_reference=='bottom':boxes[:,2]+=boxes[:,5]/2
    elif z_reference!='center':raise ValueError(z_reference)
    box_frame=box_frame.upper()
    if box_frame=='CLIDAR':
        T=read_T_base_clidar() if T_base_clidar is None else np.asarray(T_base_clidar,dtype=np.float64)
        xyz_h=np.concatenate((boxes[:,:3],np.ones((len(boxes),1))),axis=1)
        boxes[:,:3]=(xyz_h@T.T)[:,:3]
        dirs=np.stack((np.cos(boxes[:,6]),np.sin(boxes[:,6]),np.zeros(len(boxes))),axis=1)
        rot=dirs@T[:3,:3].T
        boxes[:,6]=np.arctan2(rot[:,1],rot[:,0])
    elif box_frame!='BASELINK':raise ValueError(f'Unsupported box_frame {box_frame}')
    return boxes


def parse_box_annotations(sample,box_frame=DEFAULT_BOX_FRAME,T_base_clidar=None,z_reference='center',only_ignored=False,return_indices=False):
    annos=sample.get('annos',{})
    for key in ('gt_boxes','gt_boxes_3d','boxes_3d'):
        if key in annos:
            v=annos[key]
            if hasattr(v,'tensor'):v=v.tensor
            if isinstance(v,torch.Tensor):v=v.detach().cpu().numpy()
            arr=np.asarray(v,dtype=np.float64)
            break
    else:raise KeyError(f'Sample {sample.get("token")} annos missing 3D boxes')
    if arr.size==0:arr=np.empty((0,7),dtype=np.float64)
    if arr.ndim!=2 or arr.shape[1]<7:raise ValueError(f'Invalid 3D boxes {arr.shape} in token {sample.get("token")}')
    if 'gt_names' in annos:
        labels=names_to_ids(annos['gt_names'])
    else:
        raise KeyError(f'Sample {sample.get("token")} missing gt_names: numeric IDs may be in a different ROSA class order')
    if len(labels)!=len(arr):raise ValueError(f'Class labels != boxes for {sample.get("token")}')
    boxes=boxes_to_baselink(arr,box_frame,T_base_clidar,z_reference)
    # Local visibility is clipped later by target encoder, but remove malformed boxes.
    keep=np.isfinite(boxes).all(axis=1)&(boxes[:,3:6]>0).all(axis=1)
    ignored=np.asarray(annos.get('gt_ignore',np.zeros(len(boxes),dtype=bool)),dtype=bool)
    if ignored.shape!=(len(boxes),):raise ValueError('gt_ignore must match annotation boxes')
    if ignored.any() and sample.get('metainfo',{}).get('temporal_split')!='train':
        raise ValueError('Ignored annotations are TRAIN-only; validation GT must remain complete')
    keep&=ignored if only_ignored else ~ignored
    out=np.concatenate((boxes[keep],labels[keep,None].astype(np.float64)),axis=1)
    values=torch.as_tensor(out,dtype=torch.float32)
    return (values,np.flatnonzero(keep)) if return_indices else values


def read_T_base_clidar(path=None):
    data=json.loads(Path(path or DEFAULT_CALIBRATION).read_text())
    extr=data['extrinsics']['CLIDAR']
    if extr['from']!='CLIDAR' or extr['to']!='BASELINK':raise ValueError('CLIDAR extrinsics must map CLIDAR to BASELINK')
    T=np.asarray(extr['matrix'],np.float64)
    if (T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1])
            or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-2)
            or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-2)):
        raise ValueError('Invalid CLIDAR transform')
    return T


def photometric_augment(images):
    """TRAIN-only appearance regularization; never move pixels or change the rig."""
    cameras=len(images)
    gain=images.new_empty(cameras,1,1,1).uniform_(.7,1.3)
    contrast=images.new_empty(cameras,1,1,1).uniform_(.75,1.25)
    color=images.new_empty(cameras,3,1,1).uniform_(.85,1.15)
    gamma=images.new_empty(cameras,1,1,1).uniform_(.85,1.15)
    mean=images.mean(dim=(1,2,3),keepdim=True)
    return (((images-mean)*contrast+mean)*gain*color).clamp(0,1).pow(gamma)


class RosaCombinedDataset(Dataset):
    def __init__(self,root,ann_file,box_frame=DEFAULT_BOX_FRAME,calibration=None,z_reference='center',
                 strict_size=True,expected_size=(800,640),cfg=None,augment=False,native_image_sizes=None,
                 canonical_calibration=None, sequence_calibration=None):
        self.root=Path(root).resolve()
        self.annotation_path=self.root/ann_file if not Path(ann_file).is_absolute() else Path(ann_file)
        self.annotation=load_annotations(self.annotation_path)
        self.rows=self.annotation['data_list']
        prepared=self.annotation.get('near24_annotations')
        if prepared:
            digest=hashlib.sha256(Path(calibration or DEFAULT_CALIBRATION).read_bytes()).hexdigest()
            if prepared['source_calibration_sha256']!=digest or box_frame.upper()!='CLIDAR' or z_reference!='center':
                raise ValueError('The prepared 24 m labels require their original CLIDAR-to-BASELINK calibration')
        self.box_frame=box_frame.upper()
        self.z_reference=z_reference
        self.T_base_clidar=read_T_base_clidar(calibration) if self.box_frame=='CLIDAR' else None
        self.strict_size=strict_size;self.expected_size=expected_size
        self.native_image_sizes=native_image_sizes
        self.canonical_maps={}
        self.sequence_camera_maps={}
        self.sequence_lidar_transforms={}
        if canonical_calibration is not None:
            from .canonical_warp import build_fisheye_maps
            from .geometry import load_cameras, resized_camera_intrinsics
            source=load_cameras(calibration)
            canonical=load_cameras(canonical_calibration)
            if any((camera.width,camera.height)!=tuple(expected_size) for camera in canonical):
                raise ValueError('Canonical calibration dimensions must match model input size')
            self.native_image_sizes={camera.name:(camera.width,camera.height) for camera in source}
            self.canonical_maps=build_fisheye_maps(calibration,canonical_calibration)
            for src,dst in zip(source,canonical):
                resized=resized_camera_intrinsics(src.intrinsic,src.width,src.height,*expected_size)
                if (np.allclose(resized,dst.intrinsic,rtol=0,atol=1.e-10)
                        and np.allclose(src.distortion,dst.distortion,rtol=0,atol=1.e-12)
                        and np.allclose(src.T_base_cam,dst.T_base_cam,rtol=0,atol=1.e-12)):
                    # Keep the antialiased resize used by the original rig.
                    del self.canonical_maps[src.name]
        for sequence, (native, target) in (sequence_calibration or {}).items():
            if canonical_calibration is None:
                raise ValueError('Sequence calibration requires canonical camera preprocessing')
            self.sequence_camera_maps[sequence] = (
                {camera.name: (camera.width, camera.height) for camera in load_cameras(native)},
                build_fisheye_maps(native, target))
            if self.box_frame == 'CLIDAR':
                self.sequence_lidar_transforms[sequence] = read_T_base_clidar(native)
        self.requires_native_images=canonical_calibration is not None
        self.augment=augment
        self.cfg=cfg
        self.range_filtered_boxes=0
        self.gt_counts={name:0 for name in CLASSES}
        # Precache compact GT tensors; this also rejects mismatched taxonomies before training.
        self.boxes=[];self.ignore_boxes=[];self.box_source_indices=[]
        for s in self.rows:
            transform = self.sequence_lidar_transforms.get(
                s.get('metainfo', {}).get('sequence_id'), self.T_base_clidar)
            b,indices=parse_box_annotations(s,self.box_frame,transform,self.z_reference,return_indices=True)
            ignored=parse_box_annotations(s,self.box_frame,transform,self.z_reference,only_ignored=True)
            if cfg is not None:
                keep=in_bev_range(b,cfg)
                self.range_filtered_boxes+=int((~keep).sum())
                b=b[keep];indices=indices[keep.numpy()]
            self.boxes.append(b);self.box_source_indices.append(indices)
            self.ignore_boxes.append(ignored)
            for i in range(len(CLASSES)):
                self.gt_counts[CLASSES[i]]+=int((b[:,-1]==i).sum())

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        sample=self.rows[index]
        cam_dict=sample['cam_info']['cam_fisheye']
        native_sizes, maps = self.sequence_camera_maps.get(
            sample.get('metainfo', {}).get('sequence_id'), (self.native_image_sizes, self.canonical_maps))
        image_list=[]
        available=[]
        for cam in CAMERAS:
            entry=camera_entry(cam_dict,cam)
            available.append(entry.get('image_valid', True))
            if not available[-1]:
                width,height=self.expected_size
                image_list.append(torch.zeros((3,height,width),dtype=torch.float32))
                continue
            rel=Path(entry['cam_path'])
            if rel.is_absolute() or '..' in rel.parts:raise ValueError(f'Unsafe camera path: {rel}')
            path=self.root/rel
            with Image.open(path) as im:
                im=im.convert('RGB')
                if self.requires_native_images and im.size!=tuple(native_sizes[cam]):
                    raise ValueError(f'Canonical warp requires native image size {native_sizes[cam]}: {path}')
                if native_sizes is not None and im.size not in (self.expected_size,tuple(native_sizes[cam])):
                    raise ValueError(f'Image size differs from calibrated native/network size: {im.size}: {path}')
                if im.size!=self.expected_size and cam not in maps:
                    if self.strict_size and not self.requires_native_images:
                        raise ValueError(f'Expected pre-resized {self.expected_size} image, got {im.size}: {path}')
                    if native_sizes is None and (im.width*self.expected_size[1]) != (im.height*self.expected_size[0]):
                        raise ValueError(f'Nonmatching aspect ratio of {im.size} for {path}; prepare images first')
                    im=resize_camera_image(im,*self.expected_size)
                array=np.asarray(im,dtype=np.uint8)
            if cam in maps:
                import cv2
                map_x,map_y=maps[cam]
                array=cv2.remap(array,map_x,map_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            image_list.append(torch.from_numpy(array.copy()).permute(2,0,1).float()/255.)
        images=torch.stack(image_list)
        if self.augment:
            # Photometry only: pixel coordinates and the OpenCV LUT stay fixed.
            images=photometric_augment(images)
        images=normalize_imagenet(images[None])[0]
        if not all(available):
            images[torch.tensor([not valid for valid in available])]=0.
        boxes=self.boxes[index]
        if len(self.ignore_boxes[index]):
            # Internal -1 sentinel reaches target construction ONLY, never class
            # priors, metrics or teacher matching. Do not turn uncertain GT into
            # either foreground supervision or a dense background penalty.
            ignored=self.ignore_boxes[index].clone();ignored[:,7]=-1
            boxes=torch.cat((boxes,ignored))
        return images,boxes,str(sample['token'])


def collate_samples(examples):
    images,boxes,tokens=zip(*examples)
    return torch.stack(images),list(boxes),list(tokens)
