#!/usr/bin/env python3
"""Render native fisheye box projections with synchronized LiDAR when available."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_near24_lidar import LidarArchive, read_xyz, source_archives
from raybev.canonical_warp import build_fisheye_maps
from raybev.config import CLASSES
from raybev.geometry import load_cameras, project_fisheye
from raybev.near24 import decode_near24, load_checkpoint
from raybev.near24_appearance import Near24AppearanceHeading
from raybev.near24_refinement import Near24Refiner, apply_profile
from raybev.preprocessing import normalize_imagenet, resize_camera_image
from raybev.rosa_dataset import RosaCombinedDataset, camera_entry, load_annotations, read_T_base_clidar
from raybev.yolo26 import sha256


CAMERA_LABELS = ('Front', 'Rear', 'Left', 'Right')
CORNERS = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)])
EDGES = np.array(((0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7),
                  (0, 4), (1, 5), (2, 6), (3, 7)))
EDGE_FRACTIONS = np.linspace(0, 1, 9)[:, None]
WIDTH, HEIGHT = 1340, 736
TILE_W, TILE_H = 430, 344
BEV_ORIGIN = np.array([1100, 382])
BEV_SCALE = 9.
GT_COLOR = (190, 190, 190)
PRED_COLOR = (52, 222, 255)


@dataclass
class Frame:
    images: list
    truth: np.ndarray
    caption: str
    cloud: Path = None


def validation_frames(args, model, state, source, canonical):
    for path, key in ((source, 'source_calibration_sha256'), (args.val_ann, 'val_annotations_sha256')):
        if sha256(path) != state['provenance'][key]:
            raise ValueError(f'{path} differs from checkpoint provenance')
    data = RosaCombinedDataset(args.root, args.val_ann.resolve(), calibration=source,
                               canonical_calibration=canonical, cfg=model.cfg)
    sequences = {str(row["metainfo"]["sequence_id"]) for row in data.rows}
    archives = {name: LidarArchive(path) for name, path in source_archives(args.root, []).items()
                if name in sequences}
    cameras = load_cameras(source)
    frames = []
    for index, row in enumerate(data.rows):
        info = row['metainfo']
        sequence = str(info['sequence_id'])
        camera_data = row['cam_info']['cam_fisheye']
        pcl, _ = archives[sequence].scan(row)
        paths = [args.root / camera_entry(camera_data, camera.name)['cam_path'] for camera in cameras]
        frames.append(Frame(paths, data.boxes[index].numpy(), f'{sequence}  |  {row["token"]}',
                            pcl if pcl.is_file() else None))
    return frames, cameras, data.canonical_maps, data.T_base_clidar


def bag_frames(args, model, canonical):
    calibration = args.root / 'calibration.json'
    cameras = load_cameras(calibration)
    # Keep the checkpoint's network lens and grid. Bind the lift to the actual
    # recording's optical centers and rotations instead of shifting images in 2D.
    document = json.loads(canonical.read_text())
    actual = json.loads(calibration.read_text())
    for camera in cameras:
        document['extrinsics'][camera.name] = actual['extrinsics'][camera.name]
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / 'bag_canonical.json'
        target.write_text(json.dumps(document))
        maps = build_fisheye_maps(calibration, target)
        model.lift = model.new_lift(target)
    metadata_path = args.root / 'metadata.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    transform = (read_T_base_clidar(calibration)
                 if metadata.get('cloud_coordinate_frame') == 'CLIDAR' else None)
    frames = []
    with (args.root / 'manifest.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            paths = [args.root / row[camera.name.lower() + '_path'] for camera in cameras]
            if any(not path.is_file() or abs(int(row[camera.name.lower() + '_delta_ns'])) > 100_000_000
                   for camera, path in zip(cameras, paths)):
                continue
            cloud = None
            if transform is not None and row.get('lidar_pcd'):
                relative = Path(row['lidar_pcd'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError(f'Unsafe LiDAR path {relative}')
                path = args.root / relative
                if path.is_file():
                    cloud = path
            timestamp = row['timestamp_ns']
            token = row.get('token', timestamp)
            frame_caption = timestamp if token == timestamp else f'{token}  |  {timestamp}'
            frames.append(Frame(paths, np.empty((0, 8)), frame_caption, cloud))
    return frames, cameras, maps, transform


def validation_poses(annotation, base_from_lidar):
    lidar_from_base = np.linalg.inv(base_from_lidar)
    poses = []
    for row in load_annotations(annotation)['data_list']:
        data = row['metainfo']
        pose = np.asarray(data['T_world_CLIDAR']) @ lidar_from_base
        yaw = math.atan2(pose[1, 0], pose[0, 0])
        poses.append(dict(sequence=str(data['sequence_id']), token=str(row['token']),
                          time_ns=int(data['acquisition_timestamp_ns']),
                          pose=[float(pose[0, 3]), float(pose[1, 3]), yaw]))
    return poses


def bag_poses(root, frames):
    with (root / 'odometry.csv').open(newline='') as stream:
        rows = {row['token']: row for row in csv.DictReader(stream)}
    poses = []
    for frame in frames:
        token, timestamp = map(str.strip, frame.caption.split('|'))
        row = rows.get(token)
        pose = None
        if row and all(row[field] for field in ('x', 'y', 'yaw', 'sensor_timestamp_ns')):
            if abs(int(row['sensor_timestamp_ns']) - int(timestamp)) <= 100_000_000:
                values = [float(row[field]) for field in ('x', 'y', 'yaw')]
                if np.isfinite(values).all():
                    pose = values
        poses.append(dict(sequence='2026_11_27_08_23_55', token=token, time_ns=int(timestamp), pose=pose))
    return poses


def read_images(paths, cameras, maps, cfg):
    native = []
    inputs = []
    for path, camera in zip(paths, cameras):
        with Image.open(path) as image:
            image = image.convert('RGB')
            if image.size != (camera.width, camera.height):
                raise ValueError(f'Unexpected native image dimensions for {path}')
            native.append(cv2.resize(np.asarray(image), (TILE_W, TILE_H),
                                     interpolation=cv2.INTER_AREA)[..., ::-1].copy())
            if cfg is None:
                continue
            if camera.name in maps:
                x, y = maps[camera.name]
                network = cv2.remap(np.asarray(image), x, y, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT)
            else:
                network = np.asarray(resize_camera_image(image, cfg.image_width, cfg.image_height)).copy()
        inputs.append(network)
    if cfg is None:
        return native, None
    tensor = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2).float().div_(255)
    return native, normalize_imagenet(tensor[None])


def corners(box):
    c, s = np.cos(box[6]), np.sin(box[6])
    return (CORNERS * box[3:6]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + box[:3]


def caption(image, text, xy, size=.5, color=(236, 236, 236)):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (16, 16, 16), 3, cv2.LINE_AA)
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def project_boxes(tile, camera, boxes, color, labels):
    if not len(boxes):
        return
    wire = np.array([corners(box)[EDGES] for box in boxes])
    start, end = wire[:, :, 0], wire[:, :, 1]
    world = start[:, :, None] + (end - start)[:, :, None] * EDGE_FRACTIONS
    uv, visible, _ = project_fisheye(world.reshape(-1, 3), camera)
    uv = uv.reshape(len(boxes), len(EDGES), len(EDGE_FRACTIONS), 2)
    uv = np.rint((uv + .5) * [TILE_W/camera.width, TILE_H/camera.height] - .5).astype(np.int32)
    visible = visible.reshape(uv.shape[:-1])
    for idx, box in enumerate(boxes):
        points, keep = uv[idx], visible[idx]
        segments = np.stack((points[:, :-1], points[:, 1:]), axis=2)
        segments = segments[keep[:, :-1] & keep[:, 1:]]
        if not len(segments):
            continue
        cv2.polylines(tile, list(segments), False, color, 2 if labels else 1, cv2.LINE_AA)
        if labels:
            x, y = points[keep].min(axis=0)
            anchor = (max(3, min(int(x), TILE_W - 100)), max(42, int(y) - 3))
            caption(tile, f'{CLASSES[int(box[7])]} {box[8]:.2f}', anchor, .43, color)


def bev_pixel(xy):
    return np.rint(BEV_ORIGIN - np.asarray(xy)[..., ::-1] * BEV_SCALE).astype(np.int32)


def draw_bev(canvas, frame, predicted, transform):
    center = tuple(BEV_ORIGIN)
    for radius in (8, 16, 20, 24):
        cv2.circle(canvas, center, round(radius * BEV_SCALE), (69, 72, 78), 1, cv2.LINE_AA)
    for radius in (8, 16, 20, 24):
        caption(canvas, f'{radius} m', (1106, 379 - round(radius * BEV_SCALE)), .34)
    if frame.cloud is not None:
        points = read_xyz(frame.cloud) @ transform[:3, :3].T + transform[:3, 3]
        keep = ((points[:, :2]**2).sum(axis=1) <= 24**2) & (points[:, 2] > -3.) & (points[:, 2] < 5.)
        points = points[keep]
        pixels = bev_pixel(points[:, :2])
        brightness = np.clip(135 + 50 * points[:, 2], 70, 230).astype(np.uint8)
        canvas[pixels[:, 1], pixels[:, 0]] = brightness[:, None]
        caption(canvas, f'Synchronized LiDAR  |  {len(points):,} points shown', (874, 61))
    else:
        caption(canvas, 'No LiDAR point cloud for this recording', (874, 61))
    for boxes, color in ((frame.truth, GT_COLOR), (predicted, PRED_COLOR)):
        for box in boxes:
            outline = bev_pixel(corners(box)[[0, 1, 3, 2], :2])
            cv2.polylines(canvas, [outline], True, color, 1, cv2.LINE_AA)
            endpoint = box[:2] + box[3] * .5 * np.array([np.cos(box[6]), np.sin(box[6])])
            cv2.arrowedLine(canvas, tuple(bev_pixel(box[:2])), tuple(bev_pixel(endpoint)),
                            color, 1, cv2.LINE_AA, tipLength=.27)
    cv2.drawMarker(canvas, center, (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
    caption(canvas, 'Up is forward  |  View centered on ego', (874, 708), .46)


def render_frame(frame, native, cameras, predictions, transform, title, legend):
    canvas = np.full((HEIGHT, WIDTH, 3), (21, 24, 29), np.uint8)
    for k, (image, camera) in enumerate(zip(native, cameras)):
        tile = image.copy()
        project_boxes(tile, camera, frame.truth, GT_COLOR, labels=False)
        project_boxes(tile, camera, predictions, PRED_COLOR, labels=True)
        caption(tile, CAMERA_LABELS[k], (9, 23), .65)
        y, x = divmod(k, 2)
        canvas[40+y*TILE_H:40+(y+1)*TILE_H, x*TILE_W:(x+1)*TILE_W] = tile
    draw_bev(canvas, frame, predictions, transform)
    caption(canvas, title, (12, 25), .57)
    caption(canvas, legend, (874, 85), .46)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--val-ann', type=Path)
    parser.add_argument('--score', type=float, default=.10)
    parser.add_argument('--fps', type=float, required=True)
    parser.add_argument('--title', help='Recording name displayed above the camera views')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--refinement-profile', type=Path)
    parser.add_argument('--appearance-heading', type=Path, help='Offline camera-crop heading checkpoint')
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.output.exists():
        parser.error('Choose a valid shard and new output')
    if args.refinement_profile and args.shards != 1:
        parser.error('Causal refinement requires an unsharded sequence')
    profile = json.loads(args.refinement_profile.read_text()) if args.refinement_profile else None
    tracker = Near24Refiner() if profile else None
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    appearance = Near24AppearanceHeading(args.appearance_heading, args.device) if args.appearance_heading else None
    source = args.checkpoint.parent / 'source_calibration.json'
    canonical = args.checkpoint.parent / 'canonical_calibration.json'
    model, state = load_checkpoint(args.checkpoint, canonical)
    if args.val_ann:
        frames, cameras, maps, transform = validation_frames(args, model, state, source, canonical)
    else:
        frames, cameras, maps, transform = bag_frames(args, model, canonical)
    model.to(args.device)
    tiles = np.array_split(np.arange(len(frames)), args.shards)[args.shard][:args.limit]
    if tracker:
        poses = (validation_poses(args.val_ann, transform) if args.val_ann
                 else bag_poses(args.root, frames))
        tiles = sorted(range(len(frames)), key=lambda i: (
            poses[i]['sequence'], poses[i]['time_ns'], i))[:args.limit]
    if not len(tiles):
        raise ValueError('No frames in this shard')
    argv = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pixel_format', 'bgr24',
            '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(args.fps), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'ultrafast', '-crf', '20',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.output)]
    with subprocess.Popen(argv, stdin=subprocess.PIPE) as encoder, torch.inference_mode():
        for count, index in enumerate(tiles, 1):
            frame = frames[index]
            native, inputs = read_images(frame.images, cameras, maps, model.cfg)
            predictions = decode_near24(model(inputs.to(args.device)), model.cfg,
                                        score_floor=.01 if tracker else args.score)[0].cpu().numpy()
            if tracker:
                row = poses[index]
                evidence = tracker.update(predictions, row['sequence'], row['time_ns'], row['pose'])
                predictions = apply_profile(predictions, evidence, profile)
                predictions = predictions[predictions[:, 8] >= args.score]
            if appearance:
                predictions = appearance.refine(predictions, frame.images, cameras)
            dataset_label = args.title or ('Pinned validation' if args.val_ann else args.root.name)
            title = f'{dataset_label}  |  Epoch {state["epoch"]}  |  {index+1}/{len(frames)}  |  {frame.caption}'
            legend = 'Gray: ground truth  |  ' if args.val_ann else ''
            label = 'Refined predictions' if tracker else f'Yellow: predictions >= {args.score:.2f}'
            if appearance:
                label += '  |  Camera-crop heading'
            canvas = render_frame(frame, native, cameras, predictions, transform, title, legend + label)
            encoder.stdin.write(canvas.tobytes())
            if count % 25 == 0 or count == len(tiles):
                print(f'{count}/{len(tiles)}', flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('H.264 encoder failed')


if __name__ == '__main__':
    main()
