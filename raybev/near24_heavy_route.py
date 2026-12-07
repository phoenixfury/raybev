"""Independent heavy proposals and box-region classification for near24."""

from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .detection import decode_detections, metric_to_cell, rotated_bev_nms


HEAVY_CENTER_CORRECTION_M = 2.


REGION_CLASSES = (3, 5, 4, 0, -1)  # truck, bus, van, car, background


class HeavyRegionClassifier(nn.Module):
    """Pool an oriented grid over the box while retaining its length profile."""

    def __init__(self, in_channels=32, appearance_channels=0, factorized=False, center_refinement=False, joint_readout=False):
        super().__init__()
        self.factorized = factorized
        out_channels = 4 if factorized else len(REGION_CLASSES)
        along, across = torch.meshgrid(torch.linspace(-.4, .4, 5), torch.linspace(-.4, .4, 3),
                                       indexing='ij')
        self.register_buffer('sample_grid', torch.stack((along, across), dim=-1), persistent=False)
        self.readout = nn.Sequential(nn.Linear(8 * in_channels + 3, 64), nn.ReLU(),
                                     nn.Linear(64, out_channels))
        self.center_refiner = (nn.Sequential(nn.Linear(8 * in_channels + 3, 32), nn.ReLU(),
                                             nn.Linear(32, 2)) if center_refinement else None)
        self.match_readout = (nn.Sequential(nn.Linear(8 * in_channels + 3, 32), nn.ReLU(),
                                            nn.Linear(32, 2)) if joint_readout else None)
        self.appearance_readout = (nn.Sequential(nn.Dropout(.20), nn.Linear(appearance_channels, 32),
                                                 nn.ReLU(), nn.Linear(32, out_channels))
                                   if appearance_channels else None)
        self.quality_readout = (nn.Sequential(nn.Linear(8 * in_channels + 3, 32), nn.ReLU(), nn.Linear(32, 1))
                                if appearance_channels and not factorized else None)
        # Start with a conservative background prediction so an untrained route
        # can be attached to a checkpoint while preserving its decoded boxes.
        with torch.no_grad():
            if self.center_refiner is not None:
                self.center_refiner[-1].weight.zero_()
                self.center_refiner[-1].bias.zero_()
            if self.match_readout is not None:
                self.match_readout[-1].weight.zero_()
                self.match_readout[-1].bias.fill_(-4.)
            self.readout[-1].weight.zero_()
            self.readout[-1].bias.zero_()
            if factorized:
                # Foreground, conditional truck/bus, and localization logits.
                self.readout[-1].bias[0] = -4.
                self.readout[-1].bias[3] = -2.
            else:
                self.readout[-1].bias[-1] = 2.
            if self.appearance_readout is not None:
                self.appearance_readout[-1].weight.zero_()
                self.appearance_readout[-1].bias.zero_()

    def _region_profiles(self, features, boxes, cfg):
        if len(boxes) != len(features):
            raise ValueError('One box tensor is required for each BEV feature map')
        h, w = features.shape[-2:]
        for feature, frame in zip(features, boxes):
            frame = frame[:, :7].float()
            channels = feature.shape[0]
            if not len(frame):
                yield (feature.new_empty((0, 5, channels)), feature.new_empty((0, 3, channels)),
                       frame[:, 3:6])
                continue
            points = frame[:, None, None, 3:5] * self.sample_grid[None]
            along, across = points.unbind(dim=-1)
            cos = frame[:, 6, None, None].cos()
            sin = frame[:, 6, None, None].sin()
            x = frame[:, 0, None, None] + along * cos - across * sin
            y = frame[:, 1, None, None] + along * sin + across * cos
            row, col = metric_to_cell(x, y, cfg)
            grid = torch.stack((2 * (col + .5) / w - 1, 2 * (row + .5) / h - 1), dim=-1)
            values = F.grid_sample(feature[None].float(), grid.reshape(1, -1, 3, 2),
                                   align_corners=False)
            values = values[0].permute(1, 2, 0).reshape(len(frame), 5, 3, -1)
            yield values.mean(2), values.mean(1), frame[:, 3:6].clamp(.05, 30.).log()

    def center_shifts(self, features, boxes, cfg):
        """Regress BASELINK XY shifts from ordered profiles, invariant to a yaw flip."""
        shifts = []
        for frame, (along, across, shape) in zip(boxes, self._region_profiles(features, boxes, cfg)):
            aligned = torch.cat((along.flatten(1), across.flatten(1), shape), dim=1)
            reversed_axis = torch.cat((along.flip(1).flatten(1), across.flip(1).flatten(1), shape), dim=1)
            local = .5 * (self.center_refiner(aligned).float() - self.center_refiner(reversed_axis).float())
            local = local / (local.norm(dim=1, keepdim=True) / HEAVY_CENTER_CORRECTION_M).clamp_min(1.)
            dx, dy = local.unbind(1)
            yaw = frame[:, 6].float()
            c, s = yaw.cos(), yaw.sin()
            shifts.append(torch.stack((dx*c - dy*s, dx*s + dy*c), dim=1))
        return shifts

    def forward(self, features, boxes, cfg, *, appearance=None, return_quality=False):
        regions = []
        for along, across, shape in self._region_profiles(features, boxes, cfg):
            # Keep the classifier independent of the signed direction.
            profiles = torch.cat((along + along.flip(1), across + across.flip(1)), dim=1) * .5
            regions.append(torch.cat((profiles.flatten(1), shape), dim=1))
        regions = torch.cat(regions, dim=0)
        split = [len(frame) for frame in boxes]
        logits = self.readout(regions)
        if appearance is not None:
            logits = logits + self.appearance_readout(torch.cat(appearance, dim=0))
        if self.match_readout is not None:
            logits = torch.cat((logits, self.match_readout(regions)), dim=1)
        classified = list(logits.split(split))
        if return_quality:
            quality = self.quality_readout(regions)[:, 0]
            return classified, list(quality.split(split))
        return classified


@torch.no_grad()
def heavy_route_candidates(outputs, heavy_logits, cfg, *, max_candidates=16, proposal_floor=.01,
                           return_dense_subtype=False, bus_quota=0):
    """Decode independent peaks of the heavy map before six-class scoring or NMS."""
    _, offset, z, size, axis, quality, front, _ = outputs
    proposal = heavy_logits[:, :1]
    if heavy_logits.shape[1] == 6:
        size = size + heavy_logits[:, 3:6]
    proposal_cfg = replace(cfg, num_classes=1, quality_score_power=0., score_peak_mode='fused',
                           max_detections=max_candidates)
    raw = (torch.zeros_like(proposal), torch.cat((offset, z, size, axis), dim=1),
           quality, front, proposal)
    def decode(raw_output, include_cells):
        return decode_detections(raw_output, proposal_cfg, score_threshold=proposal_floor,
                                 topk=max_candidates, apply_nms=False, return_heading_confidence=True,
                                 return_cells=include_cells)

    decoded = decode(raw, return_dense_subtype or bool(bus_quota))
    candidates, cells = decoded if return_dense_subtype or bus_quota else (decoded, None)
    if bus_quota:
        objectness = proposal.float().sigmoid()
        bus_probability = heavy_logits[:, 1:3].float().softmax(dim=1)[:, 1:2]
        bus_score = torch.logit(objectness * bus_probability, eps=1.e-6)
        bus_boxes, bus_cells = decode((*raw[:-1], bus_score), True)
        for i, (frame, source, special, special_source) in enumerate(zip(candidates, cells, bus_boxes, bus_cells)):
            generic_count = max_candidates - bus_quota
            reserve = ~torch.isin(special_source, source[:generic_count])
            special, special_source = special[reserve][:bus_quota], special_source[reserve][:bus_quota]
            remaining = ~torch.isin(source[generic_count:], special_source)
            extra = max_candidates - min(generic_count, len(frame)) - len(special)
            candidates[i] = torch.cat((frame[:generic_count], special, frame[generic_count:][remaining][:extra]))
            cells[i] = torch.cat((source[:generic_count], special_source, source[generic_count:][remaining][:extra]))
            candidates[i][:, 8] = objectness[i, 0].flatten()[cells[i]]
    for frame in candidates:
        frame[:, 7] = REGION_CLASSES[0]
    if return_dense_subtype:
        aligned = [logits[:, source].T for logits, source in zip(heavy_logits[:, 1:3].flatten(2), cells)]
        return candidates, aligned
    return candidates


def heavy_region_log_scores(logits):
    """Log confidence for each subtype, shared by training and inference."""
    logits = logits.float()
    if logits.shape[1] == 6:
        return F.logsigmoid(logits[:, 4:6])
    return (F.logsigmoid(logits[:, :1]) + logits[:, 1:3].log_softmax(dim=1)
            + .5 * F.logsigmoid(logits[:, 3:4]))


@torch.no_grad()
def classify_heavy_candidates(features, candidates, classifier, cfg, *, appearance=None,
                              gate_floor=(0., 0.), dense_subtype=None, dense_subtype_weight=0.,
                              corrected_sources=None):
    """Reject background and light vehicles, then assign an independent score."""
    if getattr(classifier, 'factorized', False):
        classified = classifier(features, candidates, cfg, appearance=appearance)
        routed, selected = [], []
        for i, (frame, logits) in enumerate(zip(candidates, classified)):
            if dense_subtype is not None:
                # Combine subtype evidence before normalizing the two logits.
                subtype = logits[:, 1:3].float() + dense_subtype_weight * dense_subtype[i].float()
                logits = torch.cat((logits[:, :1], subtype, logits[:, 3:4]), dim=1)
            score, subtype = heavy_region_log_scores(logits).exp().max(dim=-1)
            gate = logits[:, 0].float().sigmoid()
            finite = logits.isfinite().all(dim=1)
            if corrected_sources is not None:
                source = corrected_sources[i]
                raw_count = len(frame) - len(source)
                chosen = torch.arange(raw_count, device=frame.device)
                correction = torch.arange(raw_count, len(frame), device=frame.device)
                better = finite[correction] & (~finite[source] | (score[correction] > score[source]))
                chosen[source[better]] = correction[better]
                selected.append(frame[chosen])
                frame, score, subtype, gate, finite = (value[chosen]
                                                       for value in (frame, score, subtype, gate, finite))
            keep = finite if logits.shape[1] == 6 else finite & (gate > gate.new_tensor(gate_floor)[subtype])
            detections = frame[keep]
            detections[:, 7] = subtype.new_tensor(REGION_CLASSES[:2])[subtype[keep]]
            detections[:, 8] = score[keep]
            routed.append(torch.cat((detections, gate[keep, None]), dim=1))
        return (routed, selected) if corrected_sources is not None else routed

    predict_quality = getattr(classifier, 'quality_readout', None) is not None
    if predict_quality:
        prediction = classifier(features, candidates, cfg, appearance=appearance, return_quality=True)
    else:
        prediction = classifier(features, candidates, cfg)
    if predict_quality:
        logits, quality = prediction
    else:
        logits = prediction
        quality = [None] * len(logits)
    routed = []
    for frame, scores, local_quality in zip(candidates, logits, quality):
        confidence, subtype = scores.float().softmax(dim=-1).max(dim=-1)
        if local_quality is not None:
            confidence = confidence * local_quality.float().sigmoid().sqrt()
        keep = (subtype < 2) & confidence.isfinite()
        detections = frame[keep]
        detections[:, 7] = subtype.new_tensor(REGION_CLASSES)[subtype[keep]]
        detections[:, 8] *= confidence[keep]
        routed.append(detections)
    return routed


def _merge_frame(baseline, routed, cfg, *, center_guard=False):
    if not len(routed):
        return baseline
    combined = torch.cat((baseline, routed))
    boxes = combined.detach().float().cpu().numpy()
    order = np.argsort(-boxes[:, 8], kind='stable')
    is_routed = np.arange(len(boxes)) >= len(baseline)
    center = boxes[:, :2]
    radius = np.linalg.norm(boxes[:, 3:5], axis=1) * .5
    same_class = boxes[:, 7, None] == boxes[None, :, 7]
    vehicle = np.isin(boxes[:, 7], REGION_CLASSES[:4])
    distance = np.linalg.norm(center[:, None] - center[None], axis=2)
    possible = (is_routed[:, None] | is_routed[None, :]) & (
        (same_class & (distance < radius[:, None] + radius[None, :]))
        | (~same_class & vehicle[:, None] & vehicle[None, :] & (distance <= .75)))
    if center_guard:
        # Two 50 cm matches to the same label can differ by at most 1 m.
        # A long predicted footprint alone should not hard-delete a distinct center.
        heavy = np.isin(boxes[:, 7], REGION_CLASSES[:2])
        possible &= ~(same_class & heavy[:, None] & (distance > 1.))
    keep = []
    for index in order:
        for previous in keep:
            if possible[index, previous]:
                pair = torch.from_numpy(boxes[[previous, index]])
                chosen = rotated_bev_nms(pair, cfg.nms_iou_threshold, 2, vehicle_duplicates=True)
                if len(chosen) == 1:
                    break
        else:
            keep.append(index)
            if len(keep) == cfg.max_detections:
                break
    return combined[torch.as_tensor(keep, device=combined.device)]


def merge_heavy_route(base, candidates, cfg, *, score_floor=.10, center_guard=False):
    """Apply final cutoff and merge candidates without re-suppressing base detections."""
    if len(base) != len(candidates):
        raise ValueError('Routed candidates must align with baseline detections')
    merged = []
    for baseline, routed in zip(base, candidates):
        routed = routed.to(baseline)
        keep = (routed[:, 8] > 0) & (routed[:, 8] >= score_floor) & routed.isfinite().all(1)
        merged.append(_merge_frame(baseline, routed[keep, :baseline.shape[1]], cfg, center_guard=center_guard))
    return merged
