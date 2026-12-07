"""Train-only camera heading distillation for the fixed BEV outputs."""
from collections import defaultdict
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .detection import metric_to_cell
from .near24_fresh_heading import balanced_facing_weights
from .near24_polarity import load_polarity_targets


def corroborated_facing(dataset, annotations, manifest, votes, capture, provenance, reference_sha, extension_tokens):
    """Gate vehicle facing supervision with calibrated TRAIN crop votes."""
    verified = load_polarity_targets(manifest, dataset, provenance, reference_sha, normalize=False)
    tokens = [str(row['token']) for row in dataset.rows]
    keep = [i for i, token in enumerate(tokens) if token not in extension_tokens]
    truth = np.concatenate([dataset.boxes[i].numpy() for i in keep])
    frame = np.repeat(np.arange(len(keep)), [len(dataset.boxes[i]) for i in keep])
    with np.load(capture, allow_pickle=False) as data:
        if (str(data['checkpoint_sha256'].item()) != reference_sha
                or not np.array_equal(truth, data['truth'])
                or not np.array_equal(frame, data['truth_frame'])):
            raise ValueError('Camera crop capture must match the reviewed TRAIN labels and reference')
    with np.load(votes, allow_pickle=False) as data:
        index, orientation, weight, logits, sign = (
            data[name] for name in ('index', 'orient', 'weight', 'logits', 'gt_sign'))
    if (index.ndim != 1 or index.dtype.kind not in 'iu' or np.any((index < 0) | (index >= len(truth)))
            or sign.shape != index.shape or sign.dtype != np.bool_
            or any(v.shape != (len(index), 2) or not np.isfinite(v).all()
                   for v in (orientation, weight, logits))
            or np.any(weight < 0) or np.any(truth[index, 7] != 0)):
        raise ValueError('Invalid TRAIN front/rear crop votes')
    confidence = logits[:, 0] * orientation[:, 0] * np.where(sign, 1., -1.)
    visible = weight[:, 0] > 0.
    direct = np.bincount(index, weights=weight[:, 0], minlength=len(truth))
    signed = np.bincount(index, weights=weight[:, 0] * confidence, minlength=len(truth))
    conflict = np.bincount(index, weights=visible & (confidence <= -math.log(4.)), minlength=len(truth))
    supported = (direct >= .25) & (signed >= math.log(4.) * direct) & (conflict == 0)
    filtered = {}
    annotation_mask = {}
    counts = {'forward': 0, 'backward': 0, 'oblique': 0}
    start = 0
    for token, boxes, ignored in zip(tokens, dataset.boxes, dataset.ignore_boxes):
        heavy = np.isin(boxes[:, 7].numpy(), (3, 4, 5))
        weights = np.array(annotations.get(token, [1.] * len(boxes) + [0.] * len(ignored)))
        weights[:len(boxes)] *= ~heavy
        annotation_mask[token] = weights.tolist()
        if token not in extension_tokens:
            for index, (confidence, direction) in verified.get(token, {}).items():
                if supported[start + index] and weights[index] > 0:
                    filtered.setdefault(token, {})[index] = (confidence, direction)
                    counts[{1: 'forward', -1: 'backward', 0: 'oblique'}[direction]] += 1
            start += len(boxes)
    if not counts['forward'] or not counts['backward']:
        raise ValueError('Front/rear support requires both longitudinal directions on TRAIN')
    facing, scale, audit = balanced_facing_weights(dataset, filtered, annotation_mask)
    return facing, scale, audit, counts


def load_camera_teacher(path, dataset, provenance, evidence_sha256):
    doc = json.loads(path.read_text())
    keys = ('train_annotations_sha256', 'source_calibration_sha256', 'canonical_calibration_sha256')
    if (doc['version'] != 'near24_camera_teacher_v1'
            or any(doc[key] != provenance[key] for key in keys)
            or doc['heading_evidence_sha256'] != evidence_sha256):
        raise ValueError('Camera teacher does not match the TRAIN data and heading evidence')
    parents = {}
    for row, indices in zip(dataset.rows, dataset.box_source_indices):
        if row['metainfo']['temporal_split'] != 'train':
            raise ValueError('Camera distillation requires TRAIN-only data')
        parents[str(row['token'])] = {int(raw): i for i, raw in enumerate(indices)}
    result = defaultdict(dict)
    for target in doc['targets']:
        token = target['token']
        i = parents[token][target['raw_index']]
        values = (*target['axis'], *target['front'], target['weight'])
        if i in result[token] or len(values) != 5 or not all(math.isfinite(v) and abs(v) <= 1.00001 for v in values):
            raise ValueError('Invalid or duplicate camera teacher target')
        if not 0 < values[-1] <= 1.00001:
            raise ValueError('Camera teacher target must have positive support')
        result[token][i] = values
    if not result:
        raise ValueError('No camera teacher targets')
    return dict(result)


def camera_teacher_loss(outputs, boxes, tokens, teacher, cfg, rotation):
    axis, front = outputs[4], outputs[6]
    coordinates, values = [], []
    for batch, (token, labels) in enumerate(zip(tokens, boxes)):
        if token not in teacher:
            continue
        # Collisions are excluded so a target never teaches another box's cell.
        row, col = metric_to_cell(labels[:, 0], labels[:, 1], cfg)
        cells = torch.stack(((row + .5).floor(), (col + .5).floor()), dim=1).long().tolist()
        occupied = set()
        collided = set()
        for r, c in cells:
            if (r, c) in occupied:
                collided.add((r, c))
            occupied.add((r, c))
        for index, target in teacher[token].items():
            r, c = cells[index]
            if (r, c) in collided or not (0 <= r < cfg.bev_height and 0 <= c < cfg.bev_width):
                continue
            coordinates.append((batch, r, c))
            values.append(target)
    if not coordinates:
        return axis.new_zeros((), dtype=torch.float32)
    batch, row, col = torch.tensor(coordinates, device=axis.device).unbind(1)
    desired = torch.tensor(values, device=axis.device, dtype=torch.float32)
    a = math.radians(rotation)
    goal = []
    for i, angle in ((0, 2*a), (2, a)):
        sine, cosine = desired[:, i], desired[:, i+1]
        goal.append(torch.stack((sine * math.cos(angle) - cosine * math.sin(angle),
                                 cosine * math.cos(angle) + sine * math.sin(angle)), dim=1))
    prediction = (axis[batch, :, row, col].float(), front[batch, :, row, col].float())
    error = sum(F.smooth_l1_loss(p, t, reduction='none').sum(1) for p, t in zip(prediction, goal))
    weight = desired[:, 4]
    return (error * weight).sum() / weight.sum().clamp_min(1.)
