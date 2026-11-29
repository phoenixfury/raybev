#!/usr/bin/env python3
"""Check near24 heavy labels against their sensor-clock LiDAR scans."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from raybev.config import CLASSES
from raybev.near24 import Near24Config
from raybev.near24_metrics import track_keys
from raybev.near24_training import HEAVY_CLASSES, viewpoint_bins
from raybev.rosa_dataset import RosaCombinedDataset
from raybev.yolo26 import sha256


CAMERA_KEYS = ('arc_f', 'arc_r', 'arc_sl', 'arc_sr')
VEHICLES = (CLASSES.index('car'), *HEAVY_CLASSES)


def source_archives(root, overrides):
    document = json.loads((root / 'summary.json').read_text())
    archives = {row['name']: Path(row['dataset']) for row in document['sequences']}
    archives.update({name: Path(path) for name, path in overrides})
    return archives


class LidarArchive:
    def __init__(self, path):
        metadata = json.loads((path / 'metadata.json').read_text())
        if metadata.get('cloud_coordinate_frame') != 'CLIDAR':
            raise ValueError(f'Unexpected LiDAR coordinate frame in {path}')
        self.legacy_sensor_clock = str(metadata.get('synchronization', '')).startswith(
            'camera nearest LiDAR sensor timestamp')
        self.path = path
        with (path / 'manifest.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.rows = {row['timestamp_ns']: row for row in rows}
        if len(self.rows) != len(rows):
            raise ValueError(f'Duplicate LiDAR record timestamps in {path}')

    def scan(self, annotation):
        meta = annotation['metainfo']
        token = str(annotation['token'])
        manifest = self.rows.get(token)
        if manifest is None:
            raise ValueError(f'{self.path}: no declared scan for {token}')
        relative = Path(manifest['lidar_pcd'])
        acquisition = int(meta['acquisition_timestamp_ns'])
        clock = manifest.get('camera_sync_clock', 'sensor' if self.legacy_sensor_clock else '')
        camera_target = int(manifest.get('camera_sync_target_ns', acquisition))
        if (relative.is_absolute() or '..' in relative.parts or
                relative.name != Path(annotation['pc_info']['pts_path']).name or
                int(manifest['lidar_sensor_timestamp_ns']) != acquisition or
                clock != 'sensor' or camera_target != acquisition):
            raise ValueError(f'{self.path}: scan and annotation provenance differ for {token}')
        deltas = [int(manifest[cam + '_timestamp_ns']) - acquisition if cam + '_timestamp_ns' in manifest
                  else int(manifest[cam + '_delta_ns']) for cam in CAMERA_KEYS]
        max_camera_delta_ms = max(map(abs, deltas)) / 1.e6
        return self.path / relative, max_camera_delta_ms


def read_xyz(path):
    with path.open('rb') as stream:
        header = {}
        for raw in stream:
            parts = raw.decode('ascii').strip().split()
            if parts and not parts[0].startswith('#'):
                header[parts[0]] = parts[1:]
            if parts[:1] == ['DATA']:
                break
        if (header.get('DATA') != ['binary'] or header.get('FIELDS', [])[:3] != ['x', 'y', 'z'] or
                header.get('TYPE') != ['F'] * len(header.get('FIELDS', [])) or
                header.get('SIZE') != ['4'] * len(header.get('FIELDS', [])) or
                any(value != '1' for value in header.get('COUNT', ['1']))):
            raise ValueError(f'Unsupported binary PCD fields in {path}')
        count = int(header['POINTS'][0])
        points = np.frombuffer(stream.read(), dtype='<f4').reshape(count, len(header['FIELDS']))[:, :3]
    return points[np.isfinite(points).all(axis=1)]


def to_object(points, box):
    c, s = math.cos(box[6]), math.sin(box[6])
    rotation = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=np.float32)
    return (points - box[:3]) @ rotation


def longitudinal_face(points, box, eye):
    """Vote only for an observed end with a broad, elevated LiDAR return."""
    if len(points) < 20 or abs(eye[0]) < .42 * np.linalg.norm(eye[:2]):
        return None
    side = 1 if eye[0] > 0 else -1
    projection = side * points[:, 0]
    end = float(np.quantile(projection, .94))
    surface = points[abs(projection - end) <= .22]
    if (len(surface) < 8 or np.ptp(surface[:, 1]) < min(.6, .28 * box[4]) or
            np.ptp(surface[:, 2]) < .30 or end > box[3] / 2 + .45):
        return None
    return dict(side=side, x=side * end, returns=len(surface))


def box_evidence(points, box, sensor_origin):
    # Reject points outside a small dilated oriented crop.
    half = box[3:6] / 2
    gate = math.hypot(half[0], half[1]) + 1.5
    points = points[(abs(points[:, 0] - box[0]) <= gate) & (abs(points[:, 1] - box[1]) <= gate)]
    local = to_object(points, box)
    near_xy = (abs(local[:, 0]) <= half[0] + .60) & (abs(local[:, 1]) <= half[1] + .32)
    near_ground = ((abs(local[:, 0]) <= half[0] + .55) &
                   (abs(local[:, 1]) >= half[1] + .25) & (abs(local[:, 1]) <= half[1] + 1.15) &
                   (abs(local[:, 2] + half[2]) <= .50))
    ground = local[near_ground, 2]
    floor = float(np.quantile(ground, .2)) if len(ground) >= 12 else -float(half[2])
    inside = (abs(local) <= half).all(axis=1)
    nonground = local[near_xy & (local[:, 2] > floor + .22) & (local[:, 2] <= half[2] + .5)]
    support = local[inside & (local[:, 2] > floor + .22)]
    extent = np.quantile(nonground, (.05, .95), axis=0).tolist() if len(nonground) >= 12 else None
    return dict(points_inside=int(inside.sum()), points_inside_above_road=len(support),
                road_returns=len(ground), relative_road_z=floor, cropped_foreground_returns=len(nonground),
                robust_crop_extent_local_m=extent, face=longitudinal_face(nonground, box, to_object(
                    sensor_origin[None], box)[0]))


def world_record(row, index, box, key):
    meta = row['metainfo']
    pose = np.asarray(meta['T_world_CLIDAR'])
    raw = row['annos']['gt_boxes'][index]
    world = pose[:3, :3] @ raw[:3] + pose[:3, 3]
    direction = pose[:3, :3] @ np.array([math.cos(raw[6]), math.sin(raw[6]), 0.])
    return dict(sequence=key[0], track=key[1], class_name=CLASSES[int(box[7])],
                token=str(row['token']), index=int(index), time_ns=int(meta['acquisition_timestamp_ns']),
                world_yaw=math.atan2(direction[1], direction[0]), world_xy=world[:2].tolist(),
                box_baselink=box[:7].tolist(), viewpoint=list(viewpoint_bins(box)))


def fit_motion(track):
    t = (np.array([row['time_ns'] for row in track], dtype=np.int64) - track[0]['time_ns']) * 1.e-9
    xy = np.array([row['world_xy'] for row in track])
    yaw = np.array([row['world_yaw'] for row in track])
    sizes = np.array([row['box_baselink'][3:6] for row in track])
    for i, row in enumerate(track):
        indices = np.arange(max(0, i - 3), min(len(track), i + 4))
        indices = indices[abs(t[indices] - t[i]) <= 2.]
        if len(indices) < 4 or np.ptp(t[indices]) < 1. or (np.ptp(sizes[indices], axis=0) /
                sizes[indices].min(0) > .25).any():
            continue
        design = np.column_stack((t[indices] - t[i], np.ones(len(indices))))
        estimate = np.linalg.lstsq(design, xy[indices] - xy[i], rcond=None)[0]
        speed = float(np.linalg.norm(estimate[0]))
        residual = float(np.linalg.norm(design @ estimate - xy[indices] + xy[i], axis=1).max())
        angle = math.atan2(estimate[0, 1], estimate[0, 0])
        agreement = np.cos(yaw[indices] - angle)
        if (speed < 2.5 or speed > 40. or speed * np.ptp(t[indices]) < 3. or residual > .4 or
                (abs(agreement) < math.cos(math.radians(25.))).any()):
            continue
        row['motion'] = dict(speed_mps=speed, residual_m=residual, support=len(indices),
                             direction_world_rad=angle, agrees=bool(math.cos(yaw[i] - angle) > 0.))


def length_candidate(track):
    scans = [row for row in track if row.get('lidar') and row['lidar']['face'] is not None
             and row['camera_max_delta_ms'] <= 70.]
    if len(scans) < 4:
        return None
    yaw = np.array([row['world_yaw'] for row in scans])
    axis = .5 * math.atan2(np.sin(2 * yaw).mean(), np.cos(2 * yaw).mean())
    polarity = np.cos(yaw - axis)
    if (abs(polarity) < math.cos(math.radians(28))).any():
        return None
    by_end = defaultdict(list)
    for row, direction in zip(scans, polarity):
        sign = 1 if direction > 0 else -1
        face = row['lidar']['face']
        by_end[face['side'] * sign].append((sign * face['x'], row['token']))
    if any(len(by_end[side]) < 2 for side in (-1, 1)):
        return None
    extents = [np.asarray([x for x, _ in by_end[side]]) for side in (-1, 1)]
    negative, positive = (float(np.median(values)) for values in extents)
    spread = max(float(np.ptp(values)) for values in extents)
    length = positive - negative
    shift = (positive + negative) / 2
    previous = np.asarray([row['box_baselink'][3] for row in track])
    old = float(np.median(previous))
    if (spread > .65 or abs(shift) > .75 or not .68 <= length / old <= 1.25 or
            abs(length - old) < .30 or np.ptp(previous) > .8 or negative >= 0. or positive <= 0.):
        return None
    return dict(sequence=track[0]['sequence'], track=track[0]['track'], class_name=track[0]['class_name'],
                fitted_length_m=length, longitudinal_shift_m=shift, reference_world_axis_rad=axis,
                previous_median_length_m=old, face_max_spread_m=spread, frames=len(track),
                negative_end_tokens=[token for _, token in by_end[-1]],
                positive_end_tokens=[token for _, token in by_end[1]])


def summarize(objects):
    result = {}
    for name in ('truck', 'van', 'bus'):
        group = [row for row in objects if row['class_name'] == name]
        supported = [row for row in group if row.get('lidar') is not None]
        counts = np.asarray([row['lidar']['points_inside_above_road'] for row in supported])
        result[name] = dict(boxes=len(group), tracks=len({(r['sequence'], r['track']) for r in group}),
                            scans_checked=len(supported), no_returns_above_road=int((counts == 0).sum()),
                            fewer_than_10_returns_above_road=int((counts < 10).sum()),
                            median_returns_above_road=float(np.median(counts)) if len(counts) else None,
                            near_7m_lengths=sum(abs(row['box_baselink'][3] - 7.) <= .02 for row in group),
                            maximum_camera_delta_ms=max((row['camera_max_delta_ms'] for row in supported), default=None))
    return result


def scan_split(dataset, archives, split, output):
    tracks = defaultdict(list)
    evidence = []
    transform = dataset.T_base_clidar.astype(np.float32)
    for row, boxes, indices, keys in zip(dataset.rows, dataset.boxes, dataset.box_source_indices, track_keys(dataset)):
        boxes = boxes.numpy()
        sequence = str(row['metainfo']['sequence_id'])
        labels = boxes[:, 7].astype(int)
        if not np.isin(labels, VEHICLES).any():
            continue
        points = None
        if np.isin(labels, HEAVY_CLASSES).any():
            cloud, camera_delta = archives[sequence].scan(row)
            points = read_xyz(cloud) @ transform[:3, :3].T + transform[:3, 3]
        for box, index, key, label in zip(boxes, indices, keys, labels):
            heavy = label in HEAVY_CLASSES
            if not heavy and not (split == 'train' and label in VEHICLES and key is not None):
                continue
            record = world_record(row, index, box, key or (sequence, f"unknown/{row['token']}/{index}"))
            if heavy:
                record['lidar'] = box_evidence(points, box, transform[:3, 3])
                record['pcd'] = str(cloud)
                record['camera_max_delta_ms'] = camera_delta
                evidence.append(record)
            if key is not None:
                tracks[label, key].append(record)
    candidates = []
    masks = []
    motion_counts = Counter()
    for (label, _), group in tracks.items():
        group.sort(key=lambda row: row['time_ns'])
        if split == 'train':
            fit_motion(group)
            for row in group:
                if 'motion' in row:
                    motion_counts[row['class_name']] += 1
                    if not row['motion']['agrees']:
                        masks.append(dict(row, reason='motion_opposes_label'))
            for a, b in zip(group, group[1:]):
                gap = (b['time_ns'] - a['time_ns']) * 1.e-9
                if 0. < gap <= 2. and math.cos(b['world_yaw'] - a['world_yaw']) < math.cos(math.radians(160.)):
                    for row in (a, b):
                        if 'motion' not in row:
                            masks.append(dict(row, reason='abrupt_axis_polarity_change'))
            if label in HEAVY_CLASSES:
                proposal = length_candidate(group)
                if proposal is not None:
                    candidates.append(proposal)
    with (output / f'{split}_heavy_lidar.jsonl').open('w') as stream:
        for item in evidence:
            stream.write(json.dumps(item, allow_nan=False) + '\n')
    return summarize(evidence), masks, candidates, motion_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'train-ann', 'val-ann', 'calibration', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--sequence-archive', nargs=2, action='append', default=[], metavar=('SEQUENCE', 'DIRECTORY'))
    args = parser.parse_args()
    archives = {name: LidarArchive(path) for name, path in source_archives(args.root, args.sequence_archive).items()}
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(version='near24_lidar_audit_v1', calibration_sha256=sha256(args.calibration), splits={},
                  sequence_archives={name: str(archive.path) for name, archive in archives.items()})
    for split, path in (('train', args.train_ann), ('val', args.val_ann)):
        data = RosaCombinedDataset(args.root, path.resolve(), calibration=args.calibration, cfg=Near24Config())
        stats, masks, candidates, motion = scan_split(data, archives, split, args.output)
        report['splits'][split] = dict(annotations_sha256=sha256(path), frames=len(data), heavy_classes=stats)
        if split == 'train':
            report['motion_supported_rows'] = dict(motion)
            report['facing_review'] = list({(item['token'], item['index']): item for item in masks}.values())
            report['length_review'] = candidates
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('splits', 'motion_supported_rows')}, indent=2))
    print(f"{len(report['length_review'])} length candidates and {len(report['facing_review'])} facing review rows")


if __name__ == '__main__':
    main()
