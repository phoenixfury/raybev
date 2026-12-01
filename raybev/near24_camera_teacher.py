"""Train-only camera heading distillation for the fixed BEV outputs."""
from collections import defaultdict
import json
import math

import torch
from torch.nn import functional as F

from .detection import metric_to_cell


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
