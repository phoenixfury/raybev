#!/usr/bin/env python3
"""Render ROSA versus YOLOX with validation-fitted class confidence + BEV NMS.

The YOLOX operating thresholds maximize per-class F1 at the repository's 2 m
center-distance match on VAL.  This is an operating-point visualization, not an
unbiased test-set comparison.  Raw saved YOLOX queries are decoded again so the
confidence filtering happens before class-aware rotated NMS.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
LITE = REPO / 'projects/raybev_lite'
YOLOX = REPO / 'projects/raybev_yolox'
sys.path[:0] = [str(YOLOX), str(LITE / 'scripts'), str(LITE)]

import cv2
import numpy as np
import torch

from raybev.config import CLASSES
from raybev.geometry import load_cameras
from raybev.metrics import _match_class, evaluate_detections
from raybev.rosa_dataset import RosaCombinedDataset, camera_entry
from raybev.sparse_config import SparseConfig
from raybev.sparse_model import decode_sparse
from compare_validation_rosa import (
    CAMERA_ORDER, COLORS, as_rosa_array, bev_base, cloud, draw_bev,
    draw_camera, frame_counts, sha, text,
)
from infer_validation_video import point_cloud_path, point_cloud_sources


DEFAULT_CACHE = LITE / 'analysis/rosa_v7_epoch7_vs_raybev_v10_epoch18_val_train10_seed3407'
DEFAULT_YOLOX_CACHE = LITE / 'analysis/three_model_bestmap_v7_20261118'


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def fit_f1_thresholds(predictions, truths, floor: float) -> tuple[list[float], dict]:
    """Fit score-prefix thresholds after fixed NMS, independently per class."""
    thresholds, details = [], {}
    for class_id, name in enumerate(CLASSES):
        gt = {}
        rows = []
        for frame, (pred, truth) in enumerate(zip(predictions, truths)):
            selected_gt = truth[truth[:, 7] == class_id, :7]
            if len(selected_gt):
                gt[frame] = selected_gt
            rows.extend((frame, box[:7], float(box[8])) for box in pred
                        if int(box[7]) == class_id and box[8] >= floor)
        rows.sort(key=lambda row: -row[2])
        n_gt = sum(map(len, gt.values()))
        tp, fp, _ = _match_class(rows, gt, 2.0)
        if not rows or not n_gt or not any(tp):
            threshold = 1.0
            best = dict(threshold=threshold, F1=0.0, TP=0, FP=0, FN=n_gt,
                        gt=n_gt, candidates=len(rows), reason='no_true_positive_at_or_above_floor')
        else:
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            scores = np.asarray([row[2] for row in rows])
            # A >= threshold includes a complete equal-score group.
            ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
            candidates = []
            for end in ends:
                true_pos = int(tp_cum[end]); false_pos = int(fp_cum[end])
                false_neg = n_gt - true_pos
                f1 = 2 * true_pos / max(1, 2 * true_pos + false_pos + false_neg)
                candidates.append((f1, float(scores[end]), true_pos, false_pos, false_neg))
            # Prefer the higher threshold when F1 is tied.
            f1, threshold, true_pos, false_pos, false_neg = max(
                candidates, key=lambda row: (row[0], row[1]))
            best = dict(threshold=threshold, F1=f1, TP=true_pos, FP=false_pos,
                        FN=false_neg, gt=n_gt, candidates=len(rows),
                        precision=true_pos / max(1, true_pos + false_pos),
                        recall=true_pos / max(1, n_gt))
        thresholds.append(float(best['threshold']))
        details[name] = best
    return thresholds, details


def decode_raw(raw, cfg, thresholds=None, batch_size=64):
    decoded = []
    count = len(raw['tokens'])
    keys = ('boxes', 'class_logits', 'quality_logits', 'supported', 'axis', 'facing')
    if 'objectness_logits' in raw.files:
        keys += ('objectness_logits',)
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        final = {key: torch.from_numpy(raw[key][start:end]) for key in keys}
        output = {'stages': [final]}
        values = decode_sparse(output, cfg, .01, apply_nms=True,
                               class_thresholds=thresholds)
        decoded.extend(value.numpy() for value in values)
    return decoded


def video_writer(path: Path, fps: float):
    return subprocess.Popen([
        'ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', '2560x900', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
        '-threads', '2', '-preset', 'fast', '-crf', '22', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(path),
    ], stdin=subprocess.PIPE)


def render(args, dataset, rosa, yolox, thresholds, manifest):
    sources = point_cloud_sources(args.root)
    cameras = {camera.name: camera for camera in load_cameras(args.calibration)}
    partial = args.output.with_name(args.output.stem + '.partial.mp4')
    if args.output.exists() or partial.exists():
        raise FileExistsError(f'Choose a new output path: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    process = video_writer(partial, args.fps)
    previous_scene = None
    rendered = 0
    try:
        for index, row in enumerate(dataset.rows):
            token = str(row['token'])
            meta = row['metainfo']
            gt = dataset.boxes[index].numpy()
            points = cloud(point_cloud_path(args.root, sources, row)).copy()
            if dataset.T_base_clidar is not None:
                transform = dataset.T_base_clidar
                points[:, :3] = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            base = bev_base(points)
            images, projections = {}, {}
            for name in CAMERA_ORDER:
                entry = camera_entry(row['cam_info']['cam_fisheye'], name)
                image = cv2.imread(str(args.root / entry['cam_path']))
                if image is None:
                    raise FileNotFoundError(str(args.root / entry['cam_path']))
                images[name] = image
                lidar_to_camera = np.asarray(entry['lidar2cam'])
                if dataset.T_base_clidar is not None:
                    lidar_to_camera = lidar_to_camera @ np.linalg.inv(dataset.T_base_clidar)
                projections[name] = replace(cameras[name], T_base_cam=np.linalg.inv(lidar_to_camera))

            canvas = np.full((900, 2560, 3), 15, np.uint8)
            scene = str(meta.get('scene_name', meta['sequence_id']))
            cut = scene != previous_scene
            previous_scene = scene
            text(canvas, f'VALIDATION {index + 1}/{len(dataset)} | {meta["sequence_id"]} | {token}'
                 + (' | SCENE CUT' if cut else ''), (18, 28), .6)
            panels = ((rosa[token], 'ROSA VoV99 best mAP | epoch 7 | score >= 0.10'),
                      (yolox[index], 'RayBEV YOLOX-Tiny best mAP | epoch 36 | class confidence + rotated NMS'))
            for side, (prediction, title) in enumerate(panels):
                x = side * 1280
                if side == 0:
                    prediction = prediction[prediction[:, 8] >= args.rosa_score]
                text(canvas, title, (x + 20, 68), .72, thickness=2)
                subtitle = ('fixed ROSA confidence threshold' if side == 0 else
                            'VAL-fitted F1 thresholds: ' + ', '.join(
                                f'{name} {thresholds[i]:.2f}' for i, name in enumerate(CLASSES)))
                text(canvas, subtitle, (x + 20, 100), .43)
                canvas[140:780, x:x + 640] = draw_bev(base, gt, prediction)
                for camera_index, name in enumerate(CAMERA_ORDER):
                    image = draw_camera(images[name].copy(), projections[name], gt, prediction)
                    image = cv2.resize(image, (320, 256), interpolation=cv2.INTER_AREA)
                    left = x + 640 + (camera_index % 2) * 320
                    top = 150 + (camera_index // 2) * 276
                    canvas[top:top + 256, left:left + 320] = image
                    text(canvas, name, (left + 8, top + 20), .55, thickness=2)
                text(canvas, frame_counts(prediction, gt), (x + 20, 815), .65)
                text(canvas, 'BASELINK BEV +/-48m | white dashed = GT', (x + 20, 847), .5)
                for class_index, class_name in enumerate(CLASSES):
                    text(canvas, class_name, (x + 15 + class_index * 170, 880), .5,
                         COLORS[class_index], 2)
            cv2.line(canvas, (1280, 40), (1280, 900), (100, 100, 100), 2)
            process.stdin.write(canvas.tobytes())
            rendered += 1
            if rendered in (1, 100):
                cv2.imwrite(str(args.output.with_name(args.output.stem + f'_preview_{rendered}.jpg')), canvas)
            if rendered % 50 == 0:
                print(f'Render {rendered}/{len(dataset)}', flush=True)
    finally:
        process.stdin.close()
        code = process.wait()
    if code or rendered != len(dataset):
        raise RuntimeError(f'Incomplete video: ffmpeg={code}, frames={rendered}/{len(dataset)}')
    partial.replace(args.output)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_read_frames,r_frame_rate,duration',
        '-of', 'json', str(args.output)], text=True))['streams'][0]
    if int(probe['nb_read_frames']) != len(dataset):
        raise ValueError('Encoded frame count mismatch')
    manifest['video'] = dict(path=str(args.output), sha256=sha(args.output), probe=probe)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=REPO / 'data/Custom/combined_bags_camera_ray_dedup_v2')
    parser.add_argument('--ann', type=Path,
                        default=YOLOX / 'datasets/combined_bags_camera_ray_manual_review_v7/fisheye3dod_infos_val.pkl')
    parser.add_argument('--calibration', type=Path,
                        default=YOLOX / 'configs/calibration_baselink.json')
    parser.add_argument('--yolox-checkpoint', type=Path,
                        default=YOLOX / 'work_dirs/raybev_yolox_tiny_v7_control/best_map.pt')
    parser.add_argument('--raw-queries', type=Path,
                        default=DEFAULT_YOLOX_CACHE / 'yolox_raw_queries.npz')
    parser.add_argument('--yolox-predictions', type=Path,
                        default=DEFAULT_YOLOX_CACHE / 'yolox_val_predictions.json')
    parser.add_argument('--rosa-predictions', type=Path,
                        default=DEFAULT_CACHE / 'rosa/predictions.json')
    parser.add_argument('--rosa-checkpoint', type=Path,
                        default=REPO / 'projects/ROSA/work_dirs/rosa_vov99_manual_review_v7_native_resize/best_fisheye_bev_mAP_epoch_7.pth')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=2.0)
    parser.add_argument('--rosa-score', type=float, default=.1)
    parser.add_argument('--fit-floor', type=float, default=.01)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.suffix.lower() != '.mp4':
        raise ValueError('--output must end in .mp4')
    if not 0 <= args.fit_floor <= 1 or not 0 <= args.rosa_score <= 1:
        raise ValueError('Score thresholds must be in [0,1]')
    torch.set_num_threads(2)

    state = torch.load(args.yolox_checkpoint, map_location='cpu', weights_only=False)
    cfg = SparseConfig.from_checkpoint(state)
    dataset = RosaCombinedDataset(
        args.root, args.ann, cfg=cfg, box_frame=state['box_frame'],
        calibration=args.calibration, z_reference=state['z_reference'], strict_size=False,
        native_image_sizes={camera.name: (camera.width, camera.height)
                            for camera in load_cameras(args.calibration)},
        expected_size=(cfg.image_width, cfg.image_height))
    raw = np.load(args.raw_queries)
    tokens = [str(row['token']) for row in dataset.rows]
    if list(map(str, raw['tokens'])) != tokens:
        raise ValueError('Raw-query token order differs from validation annotations')
    cached = json.loads(args.yolox_predictions.read_text())
    if cached['checkpoint_sha256'] != sha(args.yolox_checkpoint):
        raise ValueError('YOLOX cache/checkpoint mismatch')

    baseline = decode_raw(raw, cfg)
    cached_tokens = [str(frame['token']) for frame in cached['frames']]
    cached_predictions = [np.asarray(frame['detections'], np.float32).reshape(-1, 9)
                          for frame in cached['frames']]
    if cached_tokens != tokens or any(left.shape != right.shape for left, right in
                                      zip(baseline, cached_predictions)):
        raise ValueError('Raw-query replay structure differs from cached YOLOX decode')
    replay_max_abs = max((float(np.max(np.abs(left - right))) if left.size else 0.0)
                         for left, right in zip(baseline, cached_predictions))
    if replay_max_abs > 2e-6:
        raise ValueError(f'Raw-query replay differs from cached YOLOX decode: {replay_max_abs}')
    truths = [boxes.numpy() for boxes in dataset.boxes]
    thresholds, fit = fit_f1_thresholds(baseline, truths, args.fit_floor)
    yolox = decode_raw(raw, cfg, thresholds)
    operating = evaluate_detections(yolox, truths, score_threshold=0.0)

    rosa_json = json.loads(args.rosa_predictions.read_text())
    if rosa_json.get('box_origin') != 'gravity_center':
        raise ValueError('ROSA cache box origin mismatch')
    rosa = {str(frame['token']): as_rosa_array(frame, cfg, dataset.T_base_clidar)
            for frame in rosa_json['frames'] if str(frame['token']) in set(tokens)}
    if set(rosa) != set(tokens):
        raise ValueError('ROSA cache does not cover the full validation split')

    manifest = dict(
        warning='YOLOX thresholds were selected and visualized on the same validation split; do not report as test-set generalization.',
        protocol=dict(threshold_objective='maximum per-class F1', matching='class-aware center distance <2m',
                      threshold_floor=args.fit_floor, nms='class-aware rotated BEV IoU',
                      nms_iou=cfg.nms_iou_threshold, max_detections=cfg.max_detections,
                      rosa_fixed_score=args.rosa_score),
        classes=list(CLASSES), class_thresholds=thresholds, threshold_fit=fit,
        yolox_operating_results={name: {key: value for key, value in result.items()
                                 if key in ('gt_count', 'TP', 'FP', 'FN', 'precision', 'recall')}
                                 for name, result in operating['class_results'].items()},
        inputs=dict(frames=len(dataset), annotation=str(args.ann), annotation_sha256=sha(args.ann),
                    calibration=str(args.calibration), calibration_sha256=sha(args.calibration),
                    yolox_checkpoint=str(args.yolox_checkpoint), yolox_checkpoint_sha256=sha(args.yolox_checkpoint),
                    yolox_epoch=state['epoch'], raw_queries=str(args.raw_queries), raw_queries_sha256=sha(args.raw_queries),
                    raw_replay_vs_cached_max_abs=replay_max_abs,
                    rosa_checkpoint=str(args.rosa_checkpoint), rosa_checkpoint_sha256=sha(args.rosa_checkpoint),
                    rosa_predictions=str(args.rosa_predictions), rosa_predictions_sha256=sha(args.rosa_predictions)))
    print('YOLOX class thresholds:', json.dumps(dict(zip(CLASSES, thresholds))), flush=True)
    manifest = render(args, dataset, rosa, yolox, thresholds, manifest)
    manifest_path = args.output.with_suffix('.manifest.json')
    dump(manifest_path, manifest)
    print('COMPLETE', args.output, manifest_path, flush=True)


if __name__ == '__main__':
    main()
