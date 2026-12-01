"""Targeted front/rear supervision and image-condition probes for near24."""

from collections import defaultdict
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .config import CLASSES
from .near24_metrics import _match, _range, track_keys
from .near24_training import DiverseNear24Sampler


SIDE_CAMERAS = {'ARC_SL': 2, 'ARC_SR': 3}
VEHICLES = ('car', 'truck', 'van', 'bus')


def load_heading_evidence(path, dataset, provenance):
    doc = json.loads(path.read_text())
    hashes = ('train_annotations_sha256', 'source_calibration_sha256', 'canonical_calibration_sha256')
    if doc.get('version') != 'near24_heading_focus_v1' or any(doc.get(k) != provenance[k] for k in hashes):
        raise ValueError('Heading evidence differs from TRAIN labels or camera calibration')
    pending = defaultdict(dict)
    for item in doc['boxes']:
        token, index = str(item['token']), item['index']
        if index in pending[token]:
            raise ValueError(f'Duplicate heading evidence in frame {token}')
        pending[token][index] = item
    priorities = {}
    side_views = {}
    for row, indices, boxes, ignored in zip(dataset.rows, dataset.box_source_indices,
                                            dataset.boxes, dataset.ignore_boxes):
        token = str(row['token'])
        entries = pending.pop(token, {})
        if not entries:
            continue
        if row['metainfo']['temporal_split'] != 'train':
            raise ValueError('Heading evidence must bind to TRAIN only')
        weights = [0.] * (len(boxes) + len(ignored))
        views = set()
        for i, raw_index in enumerate(indices):
            if raw_index not in entries:
                continue
            item = entries.pop(raw_index)
            label = CLASSES[int(boxes[i, 7])]
            camera = item['side_camera']
            if (label not in VEHICLES or label != item['class_name'] or
                    str(row['metainfo']['sequence_id']) != item['sequence'] or
                    str(row['annos']['gt_ids'][raw_index]) != item['track'] or
                    item['priority'] not in (.35, 1.) or
                    (camera is not None and camera not in SIDE_CAMERAS) or
                    not item['motion']['agrees']):
                raise ValueError(f'Invalid heading evidence for {token}:{raw_index}')
            weights[i] = item['priority']
            if camera is not None:
                views.add(SIDE_CAMERAS[camera])
        if entries:
            raise ValueError(f'Heading evidence points outside the valid targets for {token}')
        priorities[token] = weights
        if views:
            side_views[token] = tuple(sorted(views))
    if pending or not priorities or not side_views:
        raise ValueError('Expected existing TRAIN targets and close side cameras')
    return priorities, side_views


class HeadingViewSampler(DiverseNear24Sampler):
    """Use part of the uniform budget for motion-corroborated side views."""

    def __init__(self, dataset, priorities, seed, rank, world_size):
        super().__init__(dataset, seed=seed, rank=rank, world_size=world_size)
        grouped = defaultdict(list)
        for index, (row, keys) in enumerate(zip(dataset.rows, track_keys(dataset))):
            weights = priorities.get(str(row['token']))
            if weights is None:
                continue
            for key, weight in zip(keys, weights):
                if key is not None and weight == 1.:
                    grouped[key].append(index)
        self.side_tracks = list(grouped.values())
        if not self.side_tracks:
            raise ValueError('No verified side-view tracks for heading sampling')

    def _global_draws(self):
        rng = np.random.RandomState(self.seed + self.epoch + 37041)
        for frame, label in super()._global_draws():
            if label is None and rng.rand() < .45:
                track = self.side_tracks[rng.randint(len(self.side_tracks))]
                frame = track[rng.randint(len(track))]
            yield frame, label


def heading_modules(model):
    return model.head.heading_features, model.head.predict['axis'], model.head.predict['front']


def freeze_for_heading(model):
    model.requires_grad_(False)
    for module in heading_modules(model):
        module.requires_grad_(True)


def heading_train_mode(model):
    """Keep the root in training mode so camera and BEV training inputs still work."""
    model.image_encoder.eval()
    model.head.eval()
    for module in heading_modules(model):
        module.train()


def blur_view(image, rng):
    size = rng.choice((5, 7, 9))
    if rng.random() < .8:
        kernel, pad = (1, size), (0, size // 2)
    else:
        kernel, pad = (size, 1), (size // 2, 0)
    return F.avg_pool2d(image[None], kernel, stride=1, padding=pad, count_include_pad=False)[0]


def wet_view(image, rng):
    height, width = image.shape[-2:]
    y = torch.linspace(0., 1., height, device=image.device, dtype=image.dtype)[:, None]
    x = torch.linspace(0., 1., width, device=image.device, dtype=image.dtype)[None, :]
    cx, cy = rng.uniform(.28, .72), rng.uniform(.45, .72)
    rx, ry = rng.uniform(.14, .28), rng.uniform(.14, .26)
    coverage = (1. - ((x - cx) / rx).square() - ((y - cy) / ry).square()).clamp(min=0.)
    blur = F.avg_pool2d(image[None], (1, 17), stride=1, padding=(0, 8), count_include_pad=False)
    blur = F.avg_pool2d(blur, (9, 1), stride=1, padding=(4, 0), count_include_pad=False)[0]
    veil = .83 * blur + .17 * image.mean(dim=(-2, -1), keepdim=True)
    return image.lerp(veil, (.82 * coverage.sqrt())[None])


def corrupt_side_views(images, tokens, side_views, rng, probability):
    for i, token in enumerate(tokens):
        cameras = side_views.get(token)
        if not cameras or rng.random() >= probability:
            continue
        camera = rng.choice(cameras)
        operation = rng.choice((blur_view, wet_view))
        images[i, camera] = operation(images[i, camera], rng)


def close_side_mask(boxes):
    radius = np.hypot(boxes[:, 0], boxes[:, 1])
    aspect = abs(np.cos(np.arctan2(boxes[:, 1], boxes[:, 0]) - boxes[:, 6]))
    return (radius <= 12.) & (aspect <= math.cos(math.radians(40.)))


def heading_view_report(predictions, truth, eligible=None):
    classes = {name: {'gt': 0, 'yaw': []} for name in VEHICLES}
    for i, (predictions_frame, truth_frame) in enumerate(zip(predictions, truth)):
        ps = predictions_frame[_range(predictions_frame, -1., 24.)]
        in_range = _range(truth_frame, -1., 24.)
        gs = truth_frame[in_range]
        side = close_side_mask(gs)
        if eligible is not None:
            side &= eligible[i][in_range]
        for box in gs[side]:
            name = CLASSES[int(box[7])]
            if name in classes:
                classes[name]['gt'] += 1
        for det, gt in _match(ps, gs, class_aware=True).items():
            name = CLASSES[int(gs[gt, 7])]
            if side[gt] and name in classes:
                delta = ps[det, 6] - gs[gt, 6]
                classes[name]['yaw'].append(abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta)))))
    report = {}
    for name, row in classes.items():
        yaw = np.asarray(row['yaw'])
        hits = int((yaw <= 30.).sum())
        report[name] = dict(gt_count=row['gt'], matched_count=len(yaw), directed_hits=hits,
                            directed_recall=hits / row['gt'] if row['gt'] else None,
                            flip_count=int((yaw > 90.).sum()),
                            directed_mae_deg=float(yaw.mean()) if len(yaw) else None,
                            axis_mae_deg=float(np.minimum(yaw, 180. - yaw).mean()) if len(yaw) else None)
    return report


def focused_selection(report):
    row = report['close_side_heading']['car']
    error = row['directed_mae_deg']
    return (row['directed_recall'] or 0., -(180. if error is None else error))
