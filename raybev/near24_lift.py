"""Fixed canonical geometry and its opset-11 packed Gather lowering."""

from dataclasses import replace
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import build_projection_lut, load_cameras


def _clockwise_rotation(angle):
    angle = -math.radians(angle)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def rotate_boxes(boxes, angle):
    rotated = boxes.clone()
    matrix = boxes.new_tensor(_clockwise_rotation(angle)[:2, :2])
    rotated[:, :2] = boxes[:, :2] @ matrix.T
    yaw = boxes[:, 6] - math.radians(angle)
    rotated[:, 6] = torch.atan2(yaw.sin(), yaw.cos())
    return rotated


def projection(cfg, calibration, angle=0):
    cameras = load_cameras(calibration)
    if any((camera.width, camera.height) != (cfg.image_width, cfg.image_height) for camera in cameras):
        raise ValueError('Lift requires the fixed canonical camera image dimensions')
    if angle:
        transform = _clockwise_rotation(angle)
        cameras = [replace(camera, T_base_cam=transform @ camera.T_base_cam) for camera in cameras]
    grids, priors, _ = build_projection_lut(cameras, cfg)
    priors = torch.from_numpy(priors)
    denominator = priors.sum((0, 1)).clamp_min(1.e-4)
    heights = priors.new_tensor(cfg.heights)[:, None, None, None]
    height = (priors * heights).sum((0, 1)) / (denominator * max(cfg.heights))
    # Preserve the position scale used by the reference V4 crop.
    x = (cfg.bev_x_max - (torch.arange(cfg.bev_height) + .5) * cfg.bev_resolution) / 48
    y = (cfg.bev_y_max - (torch.arange(cfg.bev_width) + .5) * cfg.bev_resolution) / 48
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    position = torch.stack((xx, yy, ((xx.square() + yy.square()) / 2).sqrt()))
    geometry = torch.cat((priors.sum(1).clamp(0, 1), height[None], position))[None]
    return torch.from_numpy(grids), priors / denominator, geometry


class ReferenceLift(nn.Module):
    """Reference bilinear projection with a common cross-camera/height denominator."""

    def __init__(self, cfg, calibration, angle=0):
        super().__init__()
        grid, weights, geometry = projection(cfg, calibration, angle)
        self.register_buffer('grid', grid, persistent=False)
        self.register_buffer('weights', weights, persistent=False)
        self.register_buffer('geometry', geometry, persistent=False)

    def forward(self, features, camera_body_views=False):
        batch = features.shape[0]
        planes = []
        for plane in range(len(self.grid)):
            contributions = []
            for camera in range(4):
                grid = self.grid[plane, camera][None].expand(batch, -1, -1, -1)
                value = F.grid_sample(features[:, camera], grid, align_corners=False)
                contributions.append(value * self.weights[plane, camera])
            if camera_body_views and plane == 1:
                body_views = tuple(contributions)
            planes.append(_sum_views(contributions))
        bev = torch.cat((*planes, self.geometry.expand(batch, -1, -1, -1)), 1)
        return (bev, body_views) if camera_body_views else bev


def _sum_views(views):
    return (views[0] + views[1]) + (views[2] + views[3])


class PackedLift(nn.Module):
    """SDK 9.1 lowering exercised by RayBEV YOLOX, with one constant Gather per view/plane."""

    def __init__(self, cfg, calibration):
        super().__init__()
        grid, weights, geometry = projection(cfg, calibration)
        self.cfg = cfg
        self.register_buffer('geometry', geometry, persistent=False)
        self.feature_h, self.feature_w = cfg.image_height // 8, cfg.image_width // 8
        h, w = cfg.bev_height, cfg.bev_width
        for plane in range(len(cfg.heights)):
            for camera in range(4):
                x, y = grid[plane, camera].reshape(-1, 2).unbind(1)
                x = ((x + 1) * self.feature_w - 1) / 2
                y = ((y + 1) * self.feature_h - 1) / 2
                col, row = x.floor().long(), y.floor().long()
                dx, dy = x - col, y - row
                indices, factors = [], []
                for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    xx, yy = col + ox, row + oy
                    valid = (xx >= 0) & (xx < self.feature_w) & (yy >= 0) & (yy < self.feature_h)
                    indices.append(torch.where(valid, yy * self.feature_w + xx, 0))
                    factors.append((dx if ox else 1 - dx) * (dy if oy else 1 - dy) * valid *
                                   weights[plane, camera].flatten())
                key = f'{plane}_{camera}'
                self.register_buffer(f'index_{key}', torch.stack(indices, 1).flatten(), persistent=False)
                self.register_buffer(f'weights_{key}', torch.stack(factors).reshape(1, 4, h, w), persistent=False)
        channels = cfg.feature_channels
        identity = torch.zeros(4 * channels, 1, 3, 3)
        identity[:, :, 1, 1] = 1
        repeat = torch.eye(4).repeat_interleave(channels, dim=0)[:, :, None, None]
        combine = torch.eye(channels).repeat(1, 4)[:, :, None, None]
        self.register_buffer('layout_identity', identity, persistent=False)
        self.register_buffer('corner_repeat', repeat, persistent=False)
        self.register_buffer('corner_sum', combine, persistent=False)
        self.register_buffer('seed_zero', torch.zeros(4, 4 * channels, 1, 1), persistent=False)

    def forward(self, features, camera_body_views=False):
        batch = features[0].shape[0]
        channels = self.cfg.feature_channels
        h, w = self.cfg.bev_height, self.cfg.bev_width
        pixels = self.feature_h * self.feature_w
        flat = [value.permute(0, 2, 3, 1).reshape(batch, 1, pixels, channels) for value in features]
        planes = []
        for plane in range(len(self.cfg.heights)):
            views = []
            for camera in range(4):
                key = f'{plane}_{camera}'
                selected = torch.index_select(flat[camera], 2, getattr(self, f'index_{key}'))
                selected = selected.reshape(batch, h, w, 4 * channels).permute(0, 3, 1, 2)
                selected = F.conv2d(selected, self.layout_identity, padding=1, groups=4 * channels)
                # Keep the weight expansion in the graph without folding a
                # full-resolution C128 initializer or broadcasting Mul.
                seed = getattr(self, f'weights_{key}') + F.conv2d(selected, self.seed_zero)
                weights = F.conv2d(seed, self.corner_repeat)
                views.append(F.conv2d(selected * weights, self.corner_sum))
            if camera_body_views and plane == 1:
                body_views = tuple(views)
            planes.append(_sum_views(views))
        geometry = self.geometry if torch.onnx.is_in_onnx_export() else self.geometry.expand(batch, -1, -1, -1)
        bev = torch.cat((*planes, geometry), 1)
        return (bev, body_views) if camera_body_views else bev
