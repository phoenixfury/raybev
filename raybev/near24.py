"""Sensor-to-BEV detector for the 24 m BASELINK center radius."""

from dataclasses import dataclass, replace
from functools import partial
import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .config import CLASSES, ModelConfig
from .detection import decode_detections, detection_loss
from .edgeai_vendor.yolo_pafpn import YOLOPAFPN
from .model import SeparableBlock, conv_bn_relu, fix_batchnorm_statistics
from .near24_lift import PackedLift, ReferenceLift
from .yolo26 import VARIANTS, build_backbone, sha256


ARCHITECTURE = 'raybev_lite_near24_axis_front_v1'
CAMERA_FRONT_ARCHITECTURE = 'raybev_lite_near24_axis_camera_front_v1'
BACKBONES = ('yolox_tiny', 'resnet18', 'yolo26s')
INPUT_NAMES = ('image_F', 'image_R', 'image_SL', 'image_SR')
OUTPUT_CHANNELS = dict(cls=6, off=2, z=1, dim=3, axis=2, qual=1, front=2, obj=1)
ROTATION_ANGLES = (45, 90, 135, 180, 225, 270, 315)
RGB_MEAN = (.485, .456, .406)
RGB_STD = (.229, .224, .225)


@dataclass(frozen=True)
class Near24Config(ModelConfig):
    backbone: str = 'yolox_tiny'
    bev_x_min: float = -24.
    bev_x_max: float = 24.
    bev_y_min: float = -24.
    bev_y_max: float = 24.
    bev_resolution: float = .20
    center_radius_m: float = 24.
    heights: tuple = (.4, 1.4, 2.8)
    feature_channels: int = 32
    size_encoding: str = 'shared_relative'
    regression_weights: tuple = (8., 8., 1., 1., 1., 1., 1., 1.)
    class_positive_weights: tuple = (1., 1., 1., 2., 1.25, 3.)
    class_regression_weights: tuple = (1., 1., 1., 2., 1.25, 3.)
    heavy_classification_weight: float = .25

    def validate(self):
        if self.backbone not in BACKBONES:
            raise ValueError(f'Choose a near24 backbone from {BACKBONES}')
        if ((self.bev_x_min, self.bev_x_max, self.bev_y_min, self.bev_y_max, self.center_radius_m)
                != (-24., 24., -24., 24., 24.) or self.bev_resolution not in (.2, .25)):
            raise ValueError('Near24 requires a ±24 m square and 0.20 or 0.25 m cells')
        if ((self.image_width, self.image_height, self.feature_channels, self.feature_pixel_origin)
                != (800, 640, 32, 0.) or tuple(self.heights) != (.4, 1.4, 2.8)):
            raise ValueError('Near24 requires the canonical 800×640 stride-8 C32 encoder and three lift planes')
        if (self.height_fusion, self.heading_encoding, self.heading_bins, self.facing_loss,
                self.classification_mode, self.size_encoding) != (
                'concat', 'axis_direction', 2, 'unit_vector', 'objectness_softmax', 'shared_relative'):
            raise ValueError('Near24 output contract differs from the configuration')
        ModelConfig.validate(replace(self, backbone='resnet18'))
        return self


def canonical_bgr(images):
    """Invert the dataset normalization to supply the same four BGR255 tensors as export."""
    mean = images.new_tensor(RGB_MEAN).view(3, 1, 1)
    std = images.new_tensor(RGB_STD).view(3, 1, 1)
    return ((images * std + mean) * 255.).flip(-3)


class ImageEncoder(nn.Module):
    """A stride-8 signed linear feature map with a top-down context path."""

    def __init__(self, cfg, weights=None):
        super().__init__()
        self.name = cfg.backbone
        channels = cfg.feature_channels
        if self.name == 'yolox_tiny':
            network = YOLOPAFPN(depth=.33, width=.375, act='relu', conv_focus=True, split_max_pool_kernel=True)
            for module in network.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eps, module.momentum = 1.e-3, .03
            if weights:
                state = torch.load(weights, map_location='cpu', weights_only=True)
                if (state.get('type') != 'edgeai_yolox_tiny_encoder_neck_v1' or
                        state.get('preprocess') != 'BGR float [0,255], no mean/std'):
                    raise ValueError('Use the verified EdgeAI YOLOX-Tiny encoder/neck weights')
                network.load_state_dict({
                    key[len('backbone.'):]: value for key, value in state['model'].items()
                    if key.startswith('backbone.')
                }, strict=True)
            for name in ('bu_conv2', 'C3_n3', 'bu_conv1', 'C3_n4'):
                delattr(network, name)
            self.network = network
            self.adapter = conv_bn_relu(96, channels, 1)[:2]
        else:
            scale = torch.full((3,), 1. / 255.)
            bias = torch.zeros(3)
            if self.name == 'resnet18':
                network = resnet18(weights=None)
                if weights:
                    network.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
                self.stage8 = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool,
                                            network.layer1, network.layer2)
                self.stage16, self.stage32 = network.layer3, network.layer4
                c8, c16, c32 = 128, 256, 512
                scale /= torch.tensor(RGB_STD)
                bias = -torch.tensor(RGB_MEAN) / torch.tensor(RGB_STD)
            else:
                self.network, _ = build_backbone(bool(weights), weights, backbone_name=self.name)
                # Two stride-one 3×3 max pools equal one padded 5×5 max pool.
                # The stock YOLO26 SPPF 5×5 pools partition on SDK 9.1.
                self.network[9].m = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1),
                                                  nn.MaxPool2d(3, stride=1, padding=1))
                _, c8, c16, c32 = VARIANTS[self.name]['channels']
            self.register_buffer('input_scale', (torch.eye(3).flip(1) * scale[:, None])[:, :, None, None],
                                 persistent=False)
            self.register_buffer('input_bias', bias, persistent=False)
            self.deep = conv_bn_relu(c32, 64, 1)
            self.middle = conv_bn_relu(c16 + 64, 48, 1)
            self.adapter = conv_bn_relu(c8 + 48, channels, 1)[:2]
        fix_batchnorm_statistics(self)

    def forward(self, image):
        if self.name == 'yolox_tiny':
            net = self.network
            maps = net.backbone(image)
            s8, s16, s32 = (maps[name] for name in net.in_features)
            deep = net.lateral_conv0(s32)
            middle = net.C3_p4(torch.cat((net.upsample(deep), s16), 1))
            middle = net.reduce_conv1(middle)
            fine = net.C3_p3(torch.cat((net.upsample(middle), s8), 1))
            return self.adapter(fine)
        image = F.conv2d(image, self.input_scale, self.input_bias)
        if self.name == 'resnet18':
            s8 = self.stage8(image)
            s16 = self.stage16(s8)
            s32 = self.stage32(s16)
        else:
            for index, layer in enumerate(self.network):
                image = layer(image)
                if index == 4:
                    s8 = image
                elif index == 6:
                    s16 = image
            s32 = image
        deep = _upsample(self.deep(s32))
        middle = _upsample(self.middle(torch.cat((s16, deep), 1)))
        return self.adapter(torch.cat((s8, middle), 1))


def _upsample(features):
    return F.interpolate(features, scale_factor=2., mode='nearest')


def _plain_separable(cin, cout, stride=1):
    block = SeparableBlock(cin, cout, stride)
    block.residual = False
    return block


class Near24Head(nn.Module):
    """Keep skip fusion and raw outputs explicit in the static 4D graph."""

    def __init__(self, cfg):
        super().__init__()
        self.fine = conv_bn_relu(cfg.bev_input_channels, 32, 1)
        self.down2 = _plain_separable(32, 48, 2)
        self.down4 = _plain_separable(48, 64, 2)
        self.down8 = nn.Sequential(_plain_separable(64, 96, 2), _plain_separable(96, 96))
        self.lat8 = conv_bn_relu(96, 32, 1)
        self.lat4 = conv_bn_relu(64, 24, 1)
        self.lat2 = conv_bn_relu(48, 16, 1)
        self.fuse4 = _plain_separable(64 + 32, 64)
        self.fuse2 = _plain_separable(48 + 24, 48)
        self.shared = _plain_separable(32 + 16, 32)
        self.classification = _plain_separable(32, 32)
        self.geometry = _plain_separable(32, 32)
        self.heading_features = _plain_separable(32, 32)
        self.camera_heading_projection = None
        self.predict = nn.ModuleDict({name: nn.Conv2d(32, count, 1) for name, count in OUTPUT_CHANNELS.items()})
        for layer in self.predict.values():
            nn.init.normal_(layer.weight, std=.001)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.predict['obj'].bias.fill_(math.log(.01 / .99))
            self.predict['axis'].bias[1] = 1.
        fix_batchnorm_statistics(self)

    def forward(self, bev, camera_body_views=None):
        fine = self.fine(bev)
        s2 = self.down2(fine)
        s4 = self.down4(s2)
        s8 = self.down8(s4)
        s4 = self.fuse4(torch.cat((s4, _upsample(self.lat8(s8))), 1))
        s2 = self.fuse2(torch.cat((s2, _upsample(self.lat4(s4))), 1))
        shared = self.shared(torch.cat((fine, _upsample(self.lat2(s2))), 1))
        cls = self.classification(shared)
        box = self.geometry(shared)
        heading = self.heading_features(shared)
        facing = heading
        if camera_body_views is not None:
            cues = [self.camera_heading_projection(view) for view in camera_body_views]
            facing = torch.cat((heading, *cues), dim=1)
        sources = (cls, box, box, box, heading, box, facing, cls)
        return tuple(self.predict[name](features) for name, features in zip(OUTPUT_CHANNELS, sources))

    def forward_lift(self, lift, features):
        if self.camera_heading_projection is None:
            return self(lift(features))
        return self(*lift(features, camera_body_views=True))

    @torch.no_grad()
    def enable_camera_heading_probe(self, seed, *, zero_new=False):
        """Enable an untrained fixed-shape path for compiler and board tests."""
        original = self.predict['front']
        channels_per_view = 4
        # Each body-plane view uses the original C32 image features.
        projection = nn.Conv2d(original.in_channels, channels_per_view, 1, bias=False).to(original.weight)
        self.camera_heading_projection = projection
        front = nn.Conv2d(original.in_channels + 4 * channels_per_view, original.out_channels, 1).to(original.weight)
        front.weight[:, :original.in_channels].copy_(original.weight)
        front.bias.copy_(original.bias)
        # With nonzero probe weights the compiler must keep the new path.
        generator = torch.Generator(device=front.weight.device).manual_seed(seed)
        extra = front.weight[:, original.in_channels:]
        if zero_new:
            extra.zero_()
        else:
            extra.normal_(std=.08, generator=generator)
        self.predict['front'] = front


class Near24Network(nn.Module):
    def __init__(self, cfg, calibration, weights=None, train_rotations=False):
        super().__init__()
        self.cfg = cfg.validate()
        self.image_encoder = ImageEncoder(cfg, weights)
        self.lift = ReferenceLift(cfg, calibration)
        self.rotated = nn.ModuleDict({
            str(angle): ReferenceLift(cfg, calibration, angle)
            for angle in (ROTATION_ANGLES if train_rotations else ())
        })
        self.head = Near24Head(cfg)

    def forward(self, images, rotation=0, pixel_jitter=0., camera_dropout=0.):
        b, views, _, h, w = images.shape
        features = self.image_encoder(canonical_bgr(images).reshape(b * views, 3, h, w))
        if self.training and pixel_jitter:
            theta = torch.eye(2, 3, device=features.device).expand(b * views, -1, -1).clone()
            scale = theta.new_tensor((2 * pixel_jitter / w, 2 * pixel_jitter / h))
            theta[:, :, 2] = theta[:, :, 2].uniform_(-1, 1) * scale
            coordinates = F.affine_grid(theta, features.shape, align_corners=False)
            features = F.grid_sample(features.float(), coordinates, align_corners=False)
        features = features.reshape(b, views, *features.shape[1:])
        if self.training and camera_dropout:
            drop = torch.rand(b, device=features.device) < camera_dropout
            view = torch.randint(views, (b,), device=features.device)
            keep = (torch.arange(views, device=features.device)[None] != view[:, None]) | ~drop[:, None]
            features = features * keep[:, :, None, None, None]
        if rotation and not self.training:
            raise ValueError('Metric rotation is a training augmentation')
        lift = self.rotated[str(rotation)] if rotation else self.lift
        with torch.autocast(device_type=features.device.type, enabled=False):
            if self.head.camera_heading_projection is None:
                inputs = (lift(features.float()),)
            else:
                inputs = lift(features.float(), camera_body_views=True)
        return self.head(*inputs)


class Near24Export(nn.Module):
    """Four fixed BGR255 images through encoder, lift and heads in one graph."""

    def __init__(self, model, calibration):
        super().__init__()
        self.image_encoder = model.image_encoder
        self.lift = PackedLift(model.cfg, calibration)
        self.head = model.head

    def forward(self, image_F, image_R, image_SL, image_SR):
        features = [self.image_encoder(image) for image in (image_F, image_R, image_SL, image_SR)]
        return self.head.forward_lift(self.lift, features)


def assemble_outputs(outputs):
    cls, offset, z, size, axis, quality, front, obj = outputs
    return cls, torch.cat((offset, z, size, axis), 1), quality, front, obj


def _balanced_vehicle_ranking(logits, classes, denominator, *, distributed_batch=False):
    vehicles = classes.new_tensor((0, 3, 4, 5))
    eligible = (classes[:, None] == vehicles).any(1)
    classes, logits = classes[eligible], logits[eligible]
    rivals = logits[:, vehicles].masked_fill(classes[:, None] == vehicles, float('-inf')).amax(1)
    gaps = F.softplus(.5 + rivals - logits.gather(1, classes[:, None])[:, 0])
    masks = torch.stack(((classes == 0) | (classes == 4), classes == 3, classes == 5))
    counts = masks.sum(1)
    if distributed_batch:
        dist.all_reduce(counts)
    group_means = (masks * gaps).sum(1) / counts.clamp_min(1)
    # The fixed TRAIN denominator accounts for the local batch size. DDP
    # averages these contributions to obtain the loss over the full batch.
    return group_means.sum() / (counts > 0).sum().clamp_min(1) * counts.sum() / denominator


def near24_loss(outputs, targets, cfg, facing_margin_weight=0., heavy_objectness_multiplier=1.,
                verified_facing_weight=0., verified_axis=False, verified_ungated=False, *,
                distributed_batch=False, car_heading_scale=1.):
    vehicle_ranking = _balanced_vehicle_ranking
    if distributed_batch:
        vehicle_ranking = partial(vehicle_ranking, distributed_batch=True)
    return detection_loss(assemble_outputs(outputs), targets, cfg=cfg, xy_loss_beta_m=.10,
                          vehicle_rank_loss=vehicle_ranking, facing_margin_weight=facing_margin_weight,
                          heavy_objectness_multiplier=heavy_objectness_multiplier,
                          verified_facing_weight=verified_facing_weight, verified_axis=verified_axis,
                          verified_ungated=verified_ungated, car_heading_scale=car_heading_scale)


def decode_near24(outputs, cfg, score_floor=.01):
    return decode_detections(assemble_outputs(outputs), cfg, score_threshold=score_floor,
                             return_heading_confidence=True)


def load_checkpoint(path, calibration, allow_smoke=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('architecture') not in (ARCHITECTURE, CAMERA_FRONT_ARCHITECTURE) or tuple(state.get('classes', ())) != CLASSES:
        raise ValueError('Expected a versioned near24 checkpoint with the six-class taxonomy')
    if state['partial_smoke_only'] and not allow_smoke:
        raise ValueError('A smoke checkpoint needs explicit opt-in and cannot qualify a deployment')
    if sha256(calibration) != state['provenance']['canonical_calibration_sha256']:
        raise ValueError('Canonical calibration differs from the checkpoint')
    model = Near24Network(Near24Config(**state['config']), calibration)
    if state['architecture'] == CAMERA_FRONT_ARCHITECTURE:
        model.head.enable_camera_heading_probe(0, zero_new=True)
    model.load_state_dict(state['model'], strict=True)
    return model.eval(), state
