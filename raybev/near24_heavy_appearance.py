"""Sample calibrated camera features across a proposed vehicle's body."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import load_cameras
from .near24_lift import rotate_boxes


class HeavyAppearanceSampler(nn.Module):
    """Pool visible camera features separately at three relative body heights."""

    def __init__(self, cfg, calibration):
        super().__init__()
        cameras = load_cameras(calibration)
        self.image_size = (cfg.image_width, cfg.image_height)
        if any((cam.width, cam.height) != self.image_size for cam in cameras):
            raise ValueError('Body appearance requires calibration for the canonical encoder input')
        self.channels = cfg.feature_channels
        self.feature_origin = cfg.feature_pixel_origin
        self.theta_max = math.radians(cfg.theta_max_degrees)
        self.levels = 3
        self.output_channels = self.levels * (self.channels + 1)

        transform = np.stack([np.linalg.inv(cam.T_base_cam) for cam in cameras])
        self.register_buffer('camera_rotation', torch.from_numpy(transform[:, :3, :3]).float(),
                             persistent=False)
        self.register_buffer('camera_translation', torch.from_numpy(transform[:, :3, 3]).float(),
                             persistent=False)
        self.register_buffer('intrinsics', torch.from_numpy(np.stack([cam.intrinsic for cam in cameras])).float(),
                             persistent=False)
        self.register_buffer('distortion', torch.from_numpy(np.stack([cam.distortion for cam in cameras])).float(),
                             persistent=False)

        z, x, y = torch.meshgrid(torch.tensor((-.28, 0., .33)), torch.linspace(-.44, .44, 5),
                                 torch.linspace(-.43, .43, 3), indexing='ij')
        points = torch.stack((x, y, z), dim=-1).reshape(self.levels, -1, 3)
        self.register_buffer('body_grid', points, persistent=False)

    def _project(self, points):
        # Match geometry.project_fisheye: T_CAMERA_BASELINK, followed by the
        # OpenCV equidistant theta polynomial in each camera's own coordinates.
        xyz = points[None] @ self.camera_rotation.float().transpose(1, 2)
        xyz = xyz + self.camera_translation.float()[:, None]
        x, y, z = xyz.unbind(-1)
        rho = torch.hypot(x, y)
        theta = torch.atan2(rho, z)
        t2 = theta.square()
        k1, k2, k3, k4 = self.distortion.float().unsqueeze(1).unbind(-1)
        theta_d = theta * (1. + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        scale = torch.where(rho > 1.e-10, theta_d / rho.clamp_min(1.e-10), 0.)
        xy = torch.stack((x * scale, y * scale), dim=-1)
        intrinsic = self.intrinsics.float()
        uv = xy @ intrinsic[:, :2, :2].transpose(1, 2) + intrinsic[:, None, :2, 2]
        u, v = uv.unbind(-1)
        width, height = self.image_size
        visible = ((theta <= self.theta_max) & (xyz.square().sum(-1) > .05 ** 2)
                   & xyz.isfinite().all(-1) & (u >= 0) & (u < width) & (v >= 0) & (v < height))
        # Reuse the lift's preference for central rays and valid image interior.
        margin = torch.minimum(torch.minimum(u / width, 1. - u / width),
                               torch.minimum(v / height, 1. - v / height))
        weight = (1. - (theta / self.theta_max).square()).clamp_min(.05) * (4. * margin).clamp(.1, 1.)
        return uv, visible, weight.masked_fill(~visible, 0.)

    def _sample(self, features, boxes, rotation):
        if not len(boxes):
            return features.new_empty((0, self.output_channels), dtype=torch.float32)

        boxes = boxes[:, :7].float()
        if rotation:
            # Augmentation rotates BASELINK boxes clockwise but encoder maps
            # retain their original cameras and pixels.
            boxes = rotate_boxes(boxes, -rotation)
        grid = self.body_grid.float()[None] * boxes[:, None, None, 3:6]
        x, y, z = grid.unbind(-1)
        cos = boxes[:, 6, None, None].cos()
        sin = boxes[:, 6, None, None].sin()
        points = torch.stack((x * cos - y * sin, x * sin + y * cos, z), dim=-1)
        points = points + boxes[:, None, None, :3]
        uv, visible, weight = self._project(points.reshape(-1, 3))

        height, width = features.shape[-2:]
        size = uv.new_tensor(self.image_size)
        # The first CNN sample is centred at feature_origin, and grid_sample
        # with align_corners=False adds half a feature cell to its coordinates.
        feature_size = uv.new_tensor((width, height))
        grid = 2. * ((uv - self.feature_origin) / size + .5 / feature_size) - 1.
        grid = grid.masked_fill(~visible[..., None], 2.)
        views = len(features)
        values = F.grid_sample(features.float(), grid.reshape(views, len(boxes), -1, 2),
                               align_corners=False)

        levels, samples = self.body_grid.shape[:2]
        values = values.reshape(views, self.channels, len(boxes), levels, samples)
        weights = weight.reshape(views, 1, len(boxes), levels, samples)
        pooled = (values * weights).sum((0, 4)) / weights.sum((0, 4)).clamp_min(1.e-4)
        visibility = visible.reshape(views, len(boxes), levels, samples).float().mean((0, 3))
        return torch.cat((pooled.permute(1, 2, 0).flatten(1), visibility), dim=1)

    def forward(self, features, boxes, rotation=0):
        """Return one [N, output_channels] tensor per frame, in proposal order."""
        if (features.ndim != 5 or features.shape[1:3] != (len(self.intrinsics), self.channels)
                or len(boxes) != len(features)):
            raise ValueError('Expected one box tensor per frame and canonical features [B,V,C,H,W]')
        with torch.autocast(device_type=features.device.type, enabled=False):
            return [self._sample(frame, regions, rotation) for frame, regions in zip(features, boxes)]
