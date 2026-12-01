"""Optional offline camera-appearance correction for near24 vehicle polarity."""

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from .geometry import project_fisheye


CORNERS = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)])
SIZE = 96


def view_boxes(boxes, camera):
    """Project corners, the center and both ends of the unsigned vehicle axis."""
    center = boxes[:, :3]
    angle = boxes[:, 6]
    along = np.column_stack((np.cos(angle), np.sin(angle)))
    across = np.column_stack((-along[:, 1], along[:, 0]))
    corners = CORNERS[None] * boxes[:, None, 3:6]
    points = np.zeros((len(boxes), 11, 3))
    points[:, :8, :2] = corners[:, :, :1] * along[:, None] + corners[:, :, 1:2] * across[:, None]
    points[:, :8, 2] = corners[:, :, 2]
    points[:, 9:, :2] = boxes[:, None, 3:4] * along[:, None] * np.array([[[-.46], [.46]]])
    points += center[:, None]
    uv, visible, theta = project_fisheye(points.reshape(-1, 3), camera)
    uv = uv.reshape(-1, 11, 2)
    visible = visible.reshape(-1, 11)
    corner_lo = uv[:, :8].min(axis=1)
    corner_hi = uv[:, :8].max(axis=1)
    span = corner_hi - corner_lo
    to_camera = camera.T_base_cam[:2, 3] - center[:, :2]
    toward = (to_camera * along).sum(1) / np.linalg.norm(to_camera, axis=1).clip(.01)
    rightward = (uv[:, 10, 0] - uv[:, 9, 0]) / np.maximum(span[:, 0], 1)
    valid = (visible[:, 8] & (span[:, 0] >= 19.) & (span[:, 1] >= 10.) &
             (visible[:, :8].sum(axis=1) >= 7))
    face_mode = (np.abs(toward) >= .61) & valid
    side_mode = (np.abs(rightward) >= .32) & (np.abs(toward) <= .86) & valid
    height_weight = np.clip(span[:, 1] / 50., .15, 1.2)
    centrality = np.clip(1. - theta.reshape(-1, 11)[:, 8] / np.deg2rad(118), .13, 1.)
    quality = (height_weight * centrality).astype(np.float32)
    orientation = np.column_stack((np.sign(toward), np.sign(rightward)))
    weights = np.column_stack((face_mode * quality * np.abs(toward),
                               side_mode * quality * np.abs(rightward)))
    roi = np.column_stack((corner_lo - span * .08, corner_hi + span * .08))
    return roi, orientation, weights


def extract_view_crops(boxes, paths, cameras):
    """Crop the best two visible views from unsigned 3D vehicle geometry."""
    views = [view_boxes(boxes, camera) for camera in cameras]
    quality = np.stack([weights.max(axis=1) for _, _, weights in views])
    best = np.argsort(-quality, axis=0)[:2]
    for camera, (roi, orientation, weights) in enumerate(views):
        chosen = np.flatnonzero((quality[camera] > 0) & (best == camera).any(axis=0))
        if not len(chosen):
            continue
        image = cv2.imread(str(paths[camera]), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f'Cannot read image {paths[camera]}')
        height, width = image.shape[:2]
        for index in chosen:
            left, top, right, bottom = (int(value) for value in roi[index])
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(width, right), min(height, bottom)
            if x1-x0 < 18 or y1-y0 < 10:
                continue
            crop = cv2.resize(image[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            yield index, crop, orientation[index], weights[index]


def normalized_rgb(crops):
    x = crops[..., [2, 1, 0]].permute(0, 3, 1, 2).float() / 255
    mean = x.new_tensor((.485, .456, .406))[None, :, None, None]
    std = x.new_tensor((.229, .224, .225))[None, :, None, None]
    return (x - mean) / std


class Near24AppearanceHeading:
    """Resolve the two ends of the decoded axis using native image crops."""

    def __init__(self, checkpoint, device):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        settings = state['settings']
        self.minimum_view_support = float(settings['minimum_view_support'])
        self.minimum_logit = float(settings['minimum_logit'])
        if (not np.isfinite((self.minimum_view_support, self.minimum_logit)).all()
                or min(self.minimum_view_support, self.minimum_logit) < 0):
            raise ValueError('Invalid appearance heading thresholds')
        self.device = device
        self.model = resnet18()
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)
        self.model.load_state_dict(state['model'], strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def refine(self, detections, paths, cameras):
        """Flip selected car headings by 180°. Keep original detection scores."""
        cars = np.flatnonzero(detections[:, 7] == 0)
        if not len(cars):
            return detections
        boxes = detections[cars].copy()
        old_yaw = boxes[:, 6].copy()
        boxes[:, 6] = .5 * np.arctan2(np.sin(2 * old_yaw), np.cos(2 * old_yaw))
        views = list(extract_view_crops(boxes, paths, cameras))
        if not views:
            return detections
        indices, crops, orientation, weights = map(np.asarray, zip(*views))
        x = normalized_rgb(torch.as_tensor(crops, device=self.device))
        logits = self.model(x).float()
        mirrored = self.model(x.flip(-1)).float()
        # The logits describe facing the camera and pointing image-right.
        # Reflecting the crop reverses only the second cue.
        mirrored[:, 1] *= -1
        mean = (logits + mirrored).mul(.5).cpu().numpy()
        vote = np.bincount(indices, weights=(mean * orientation * weights).sum(1), minlength=len(cars))
        total = np.bincount(indices, weights=weights.sum(1), minlength=len(cars))
        support = np.bincount(indices, weights=weights.max(1), minlength=len(cars))
        score = vote / total.clip(1e-6)
        flip = ((score < 0) != (np.cos(old_yaw-boxes[:, 6]) < 0))
        use = flip & (support > self.minimum_view_support) & (np.abs(score) >= self.minimum_logit)
        output = detections.copy()
        output[cars[use], 6] = np.arctan2(-np.sin(old_yaw[use]), -np.cos(old_yaw[use]))
        return output
