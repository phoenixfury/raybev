#!/usr/bin/env python3
"""Download public KITTI-360 inputs and build RayBEV-native annotations."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.geometry import load_cameras, project_fisheye

BASE = 'https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/'
ARCHIVES = {
    'calibration.zip': '384509ed5413ccc81328cf8c55cc6af078b8c444',
    'data_poses.zip': '89a6bae3c8a6f789e12de4807fc1e8fdcf182cf4',
    'data_3d_bboxes.zip': 'ffa164387078f48a20f0188aa31b0384bb19ce60',
}
DRIVES = (0, 2, 3, 4, 5, 6, 7, 9, 10)
SLOTS = ('ARC_F', 'ARC_R', 'ARC_SL', 'ARC_SR')  # ARC_R is the second forward view here.
CLASS_NAMES = {13: 'car', 14: 'truck', 19: 'pedestrian', 34: 'bus'}
IGNORE = {15, 16, 17, 18, 20, 33}  # trailer, caravan, motorcycle, bicycle, rider, rail


def sequence_name(drive):
    return f'2013_05_28_drive_{drive:04d}_sync'


def download_zip(root, name, folder, destination, accept, required_prefix=None):
    cache = root / '.raybev_download'
    cache.mkdir(exist_ok=True)
    marker = cache / (name + '.extracted')
    if marker.is_file():
        return
    archive = cache / name
    if not archive.is_file():
        partial = archive.with_suffix('.zip.part')
        subprocess.run(['curl', '--fail', '--location', '--retry', '5', '--continue-at', '-',
                        '--output', str(partial), BASE + folder + '/' + name], check=True)
        partial.replace(archive)
    selected = 0
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            relative = PurePosixPath(info.filename)
            if info.is_dir() or not accept(relative):
                continue
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unsafe archive member {relative}')
            if required_prefix and relative.parts[:len(required_prefix)] != required_prefix:
                raise ValueError(f'Unexpected image archive layout {relative}')
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.stat().st_size != info.file_size:
                temporary = target.with_suffix(target.suffix + '.partial')
                with bundle.open(info) as source, temporary.open('wb') as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(target)
            selected += 1
    if not selected:
        raise ValueError(f'No usable entries in {name}')
    marker.write_text(f'{selected}\n')
    archive.unlink()


def download(root, drives, stride):
    for name, folder in ARCHIVES.items():
        destination = root / 'data_poses' if name == 'data_poses.zip' else root
        def keep(path):
            return name != 'data_3d_bboxes.zip' or path.parts[:2] == ('data_3d_bboxes', 'train')
        download_zip(root, name, folder, destination, keep)
    for drive in drives:
        sequence = sequence_name(drive)
        for camera in range(4):
            prefix = (sequence, f'image_{camera:02d}', image_folder(camera))
            name = f'{sequence}_image_{camera:02d}.zip'
            def keep_image(path):
                return path.suffix.lower() == '.png' and path.stem.isdecimal() and int(path.stem) % stride == 0
            print(f'Checking {name}', flush=True)
            download_zip(root, name, 'data_2d_raw', root / 'data_2d_raw', keep_image, prefix)


def image_folder(camera):
    return 'data_rect' if camera < 2 else 'data_rgb'


def matrices(path):
    result = {}
    for line in path.read_text().splitlines():
        key, _, values = line.partition(':')
        if values.strip() and key != 'calib_time':
            result[key] = np.fromstring(values, sep=' ')
    return result


def homogeneous(values):
    matrix = np.eye(4)
    matrix[:3] = np.asarray(values).reshape(3, 4)
    return matrix


def make_calibration(folder, ground_offset):
    pose_to_base = np.diag([1., -1., -1., 1.])
    pose_to_base[2, 3] = ground_offset
    transforms = matrices(folder / 'calib_cam_to_pose.txt')
    perspective = matrices(folder / 'perspective.txt')
    intrinsics, extrinsics = {}, {}
    for camera, slot in enumerate(SLOTS):
        name = f'image_{camera:02d}'
        transform = pose_to_base @ homogeneous(transforms[name])
        if camera < 2:
            key = f'{camera:02d}'
            width, height = perspective['S_rect_' + key]
            # The full stereo P has a baseline offset. The camera-to-pose
            # already translates each optical center, so use the 3x3 part.
            intrinsic = perspective['P_rect_' + key].reshape(3, 4)[:, :3]
            rectification = np.eye(4)
            rectification[:3, :3] = perspective['R_rect_' + key].reshape(3, 3)
            transform = transform @ np.linalg.inv(rectification)
            projection = 'pinhole'
            distortion = [0.] * 4
            xi = 0.
        else:
            # OpenCV's YAML 1.0 directive is not valid in PyYAML.
            raw = (folder / f'{name}.yaml').read_text().splitlines()[1:]
            data = yaml.safe_load('\n'.join(raw))
            if data['model_type'] != 'MEI':
                raise ValueError(f'{name}: expected KITTI-360 MEI intrinsics')
            width, height = data['image_width'], data['image_height']
            values = data['projection_parameters']
            intrinsic = np.array([[values['gamma1'], 0., values['u0']],
                                  [0., values['gamma2'], values['v0']], [0., 0., 1.]])
            distortion = [data['distortion_parameters'][key] for key in ('k1', 'k2', 'p1', 'p2')]
            projection, xi = 'mei', data['mirror_parameters']['xi']
        intrinsics[slot] = dict(width=int(width), height=int(height), camera_matrix=intrinsic.tolist(),
                                distortion_coefficients=distortion, projection_for_validation=projection,
                                camera_model=projection, kitti_camera=name, xi=xi)
        extrinsics[slot] = {'from': slot, 'to': 'BASELINK', 'matrix': transform.tolist()}
    return dict(intrinsics=intrinsics, extrinsics=extrinsics, pose_ground_offset_m=ground_offset), pose_to_base


def xml_matrix(node):
    return np.fromstring(node.findtext('data'), sep=' ').reshape(int(node.findtext('rows')),
                                                                int(node.findtext('cols')))


def read_boxes(path):
    static, dynamic = [], defaultdict(list)
    for node in ET.parse(path).getroot():
        if node.find('semanticId') is None:
            continue
        label = int(node.findtext('semanticId'))
        if label not in CLASS_NAMES and label not in IGNORE:
            continue
        track = 1000 * label + int(node.findtext('instanceId'))
        frame = int(node.findtext('timestamp'))
        transform = xml_matrix(node.find('transform'))
        points = xml_matrix(node.find('vertices'))
        basis = transform[:3, :3]
        center = points.mean(0) @ basis.T + transform[:3, 3]
        dims = np.ptp(points, axis=0) * np.linalg.norm(basis, axis=0)
        direction = basis[:, 0]
        record = (label, track, center, dims, direction)
        if frame >= 0:
            dynamic[frame].append(record)
        else:
            static.append((int(node.findtext('start_frame')), int(node.findtext('end_frame')), record))
    return static, dynamic


def verified_motion(dynamic):
    tracks = defaultdict(list)
    for camera_frame, records in dynamic.items():
        for label, track, center, dims, direction in records:
            tracks[track].append((camera_frame, center, direction))
    result = set()
    for track, entries in tracks.items():
        entries.sort(key=lambda entry: entry[0])
        for first, second in zip(entries, entries[1:]):
            fa, a, da = first
            fb, b, db = second
            delta = b[:2] - a[:2]
            distance = np.linalg.norm(delta)
            if 0 < fb - fa <= 10 and distance >= .15 and all(
                    v[:2] @ delta >= .9 * np.linalg.norm(v[:2]) * distance for v in (da, db)):
                result.update(((fa, track), (fb, track)))
    return result


def process_drive(root, drive, split, cameras, pose_to_base, stride):
    seq = sequence_name(drive)
    static, dynamic = read_boxes(root / 'data_3d_bboxes' / 'train' / (seq + '.xml'))
    motion = verified_motion(dynamic)
    folders = [root / 'data_2d_raw' / seq / f'image_{i:02d}' / image_folder(i) for i in range(4)]
    frames = set.intersection(*[{int(p.stem) for p in folder.glob('*.png') if p.stem.isdecimal()}
                                for folder in folders])
    if not frames:
        raise ValueError(f'{seq}: no synchronized four-camera frames')
    pose_path = root / 'data_poses' / seq / 'poses.txt'
    poses = np.loadtxt(pose_path, ndmin=2)
    starts = sorted(static, key=lambda record: record[0])
    active = {}
    cursor = 0
    rows, tracks = [], defaultdict(set)
    for raw in poses:
        frame = int(raw[0])
        if frame not in frames or frame % stride:
            continue
        while cursor < len(starts) and starts[cursor][0] <= frame:
            first, last, record = starts[cursor]
            active[record[1]] = (last, record)
            cursor += 1
        active = {key: pair for key, pair in active.items() if pair[0] < 0 or pair[0] >= frame}
        objects = {key: pair[1] for key, pair in active.items()}
        objects.update({x[1]: x for x in dynamic.get(frame, ())})
        # Sparse annotation intervals should not create whole-frame negatives.
        if not objects:
            continue
        world_to_base = pose_to_base @ np.linalg.inv(homogeneous(raw[1:]))
        labels, ids, centers, dims, dirs = zip(*objects.values())
        centers = np.asarray(centers) @ world_to_base[:3, :3].T + world_to_base[:3, 3]
        dirs = np.asarray(dirs) @ world_to_base[:3, :3].T
        angles = np.arctan2(dirs[:, 1], dirs[:, 0])
        boxes = np.column_stack((centers, dims, angles))
        visible = np.zeros(len(boxes), dtype=bool)
        for cam in cameras:
            visible |= project_fisheye(centers, cam)[1]
        valid = np.flatnonzero(visible & (np.linalg.norm(centers[:, :2], axis=1) <= 24.)
                               & (boxes[:, 3:6] > 0.).all(1))
        annotations = dict(gt_boxes=[], gt_names=[], gt_ids=[], gt_ignore=[], gt_facing_weight=[])
        for i in valid:
            label, track = labels[i], ids[i]
            ignored = label not in CLASS_NAMES
            if ignored and split != 'train':
                continue
            name = CLASS_NAMES.get(label, 'car')
            annotations['gt_boxes'].append(boxes[i].tolist())
            annotations['gt_names'].append(name)
            annotations['gt_ids'].append(str(track))
            annotations['gt_ignore'].append(ignored)
            annotations['gt_facing_weight'].append(float((frame, track) in motion and not ignored))
            if not ignored:
                tracks[name].add(track)
        annotations['gt_boxes'] = np.asarray(annotations['gt_boxes'], dtype=np.float32).reshape(-1, 7)
        annotations['gt_ignore'] = np.asarray(annotations['gt_ignore'], dtype=bool)
        images = {slot: {'cam_path': str((folder / f'{frame:010d}.png').relative_to(root))}
                  for slot, folder in zip(SLOTS, folders)}
        rows.append(dict(token=f'{seq}/{frame:010d}', metainfo=dict(sequence_id=seq, temporal_split=split),
                         cam_info={'cam_fisheye': images}, annos=annotations))
    if not rows:
        raise ValueError(f'{seq}: no usable posed, annotated four-camera frames')
    print(f'{seq} {split}: {len(rows)} frames, tracks {dict((n, len(t)) for n,t in tracks.items())}',
          flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--prepared-dir', type=Path, help='Write annotations to a separate directory')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--ground-offset', type=float, default=.8, help='Nominal IMU height above BEV origin')
    parser.add_argument('--drives', type=int, choices=DRIVES, nargs='+', default=DRIVES)
    parser.add_argument('--val-drive', type=int, choices=DRIVES, default=7)
    parser.add_argument('--calibration-drive', type=int, choices=DRIVES, default=9)
    parser.add_argument('--skip-download', action='store_true')
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    if args.stride < 1 or args.val_drive == args.calibration_drive or not np.isfinite(args.ground_offset):
        parser.error('Require a positive stride, a finite ground offset and separate held-out drives')
    drives = tuple(dict.fromkeys(args.drives))
    if len(drives) < 3 or not {args.val_drive, args.calibration_drive}.issubset(drives):
        parser.error('Select at least three drives including validation and calibration')
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stride_file = root / '.raybev_download_stride'
    if not args.skip_download:
        if stride_file.is_file() and stride_file.read_text().strip() != str(args.stride):
            parser.error('Use a separate download root to change image stride')
        stride_file.write_text(str(args.stride) + '\n')
        download(root, () if args.metadata_only else drives, args.stride)
    if args.metadata_only:
        return
    prepared = args.prepared_dir or root / 'raybev_near24'
    prepared.mkdir(parents=True, exist_ok=True)
    calibration, pose_to_base = make_calibration(root / 'calibration', args.ground_offset)
    path = prepared / 'calibration.json'
    path.write_text(json.dumps(calibration, indent=2) + '\n')
    cameras = load_cameras(path)
    partitions = {'train': [], 'val': []}
    for drive in drives:
        split = 'val' if drive == args.val_drive else 'train'
        partitions[split].extend(process_drive(root, drive, split, cameras, pose_to_base, args.stride))
    for split, rows in partitions.items():
        name = prepared / f'{split}.pkl'
        temp = name.with_suffix('.tmp')
        with temp.open('wb') as file:
            pickle.dump({'data_list': rows}, file, protocol=4)
        temp.replace(name)
    (prepared / 'split.json').write_text(json.dumps(dict(
        val_drive=sequence_name(args.val_drive), calibration_drive=sequence_name(args.calibration_drive),
        stride=args.stride), indent=2) + '\n')


if __name__ == '__main__':
    main()
