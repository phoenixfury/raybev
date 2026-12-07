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
from .detection import decode_detections, detection_loss, in_bev_range
from .edgeai_vendor.yolo_pafpn import YOLOPAFPN
from .model import SeparableBlock, conv_bn_relu, fix_batchnorm_statistics
from .near24_heavy_appearance import HeavyAppearanceSampler
from .near24_heavy_route import (HeavyRegionClassifier, heavy_route_candidates,
                                classify_heavy_candidates, merge_heavy_route)
from .near24_lift import DepthGate, PackedLift, ReferenceLift
from .yolo26 import VARIANTS, build_backbone, sha256


ARCHITECTURE = 'raybev_lite_near24_axis_front_v1'
CAMERA_FRONT_ARCHITECTURE = 'raybev_lite_near24_axis_camera_front_v1'
BACKBONES = ('yolox_tiny', 'resnet18', 'yolo26s')
LIFT_VARIANTS = ('fixed', 'depth', 'stride4')
INPUT_NAMES = ('image_F', 'image_R', 'image_SL', 'image_SR')
OUTPUT_CHANNELS = dict(cls=6, off=2, z=1, dim=3, axis=2, qual=1, front=2, obj=1)
HEAVY_ROUTE_TOP_K = 16
HEAVY_ROUTE_V2_TOP_K = 32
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

    def __init__(self, cfg, weights=None, feature_stride=8):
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
            if feature_stride == 4:
                network.backbone.out_features = ('dark2', *network.backbone.out_features)
                self.fine_adapter = nn.Conv2d(48, channels, 1, bias=False)
                nn.init.zeros_(self.fine_adapter.weight)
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
            features = self.adapter(fine)
            if hasattr(self, 'fine_adapter'):
                features = _upsample(features) + self.fine_adapter(maps['dark2'])
            return features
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


class SpatialGate(nn.Module):
    """Reweight the coarse context before upsampling, starting at unit gain."""

    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv2d(32, 8, 1)
        self.score = nn.Conv2d(8, 1, 1)
        self.expand = nn.Conv2d(1, 32, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        nn.init.ones_(self.score.bias)
        nn.init.ones_(self.expand.weight)
        self.expand.requires_grad_(False)

    def forward(self, context):
        gain = self.score(self.reduce(context).relu()).clamp(0, 2)
        return context * self.expand(gain)


class HeavyProposalHead(nn.Module):
    """Detect trucks and buses jointly, then score their two subtypes."""

    def __init__(self, *, predict_dimensions=False):
        super().__init__()
        self.context = conv_bn_relu(64, 8, 1)
        self.detail = conv_bn_relu(32, 8, 1)
        self.predict = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)
        self.dimensions = nn.Conv2d(16, 3, 1) if predict_dimensions else None
        if self.dimensions is not None:
            nn.init.zeros_(self.dimensions.weight)
            nn.init.zeros_(self.dimensions.bias)

    def forward(self, coarse, fine):
        context = _upsample(_upsample(self.context(coarse)))
        features = torch.cat((context, self.detail(fine)), 1)
        proposal = self.predict(features)
        if self.dimensions is not None:
            return torch.cat((proposal, self.dimensions(features)), 1)
        return proposal


class Near24Head(nn.Module):
    """Keep skip fusion and raw outputs explicit in the static 4D graph."""

    def __init__(self, cfg, bev_attention=False, proposal_attention=False, heavy_proposal_head=False,
                 heavy_region_route=False, appearance_channels=0, heavy_route_v2=False,
                 heavy_center_refinement=False, heavy_joint_readout=False):
        super().__init__()
        self.fine = conv_bn_relu(cfg.bev_input_channels, 32, 1)
        self.down2 = _plain_separable(32, 48, 2)
        self.down4 = _plain_separable(48, 64, 2)
        self.down8 = nn.Sequential(_plain_separable(64, 96, 2), _plain_separable(96, 96))
        self.lat8 = conv_bn_relu(96, 32, 1)
        self.context_gate = SpatialGate() if bev_attention else None
        self.heavy_proposals = HeavyProposalHead(predict_dimensions=heavy_route_v2) if heavy_proposal_head else None
        self.heavy_region = (HeavyRegionClassifier(appearance_channels=appearance_channels,
                                                   factorized=heavy_route_v2, center_refinement=heavy_center_refinement,
                                                   joint_readout=heavy_joint_readout)
                             if heavy_region_route else None)
        self.proposal_attention = proposal_attention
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

    def shared_features(self, bev):
        fine = self.fine(bev)
        s2 = self.down2(fine)
        s4 = self.down4(s2)
        s8 = self.down8(s4)
        context = self.lat8(s8)
        if self.context_gate is not None and not self.proposal_attention:
            context = self.context_gate(context)
        s4 = self.fuse4(torch.cat((s4, _upsample(context)), 1))
        s2 = self.fuse2(torch.cat((s2, _upsample(self.lat4(s4))), 1))
        shared = self.shared(torch.cat((fine, _upsample(self.lat2(s2))), 1))
        return s4, shared

    def forward(self, bev, camera_body_views=None):
        s4, shared = self.shared_features(bev)
        cls = self.classification(shared)
        box = self.geometry(shared)
        heading = self.heading_features(shared)
        facing = heading
        if camera_body_views is not None:
            cues = [self.camera_heading_projection(view) for view in camera_body_views]
            facing = torch.cat((heading, *cues), dim=1)
        sources = (cls, box, box, box, heading, box, facing, cls)
        outputs = tuple(self.predict[name](features) for name, features in zip(OUTPUT_CHANNELS, sources))
        if self.heavy_proposals is not None:
            heavy = self.heavy_proposals(s4, shared)
            if self.heavy_region is not None:
                return outputs, shared, heavy
            boost = heavy[:, :1].clamp(0., 6.)
            subtype = heavy[:, 1:].clamp(-2., 2.) * boost.clamp(0., 1.)
            classes = outputs[0]
            classes = torch.cat((classes[:, :3], classes[:, 3:4] + boost + subtype[:, :1],
                                 classes[:, 4:5], classes[:, 5:6] + boost + subtype[:, 1:]), 1)
            outputs = (classes, *outputs[1:7], outputs[7] + boost)
        if self.proposal_attention:
            gate = self.context_gate
            correction = gate.score(gate.reduce(box).relu()).clamp(0, 2) - 1.
            outputs = (*outputs[:5], outputs[5] + correction, *outputs[6:])
        return outputs

    def forward_lift(self, lift, features, depth_gate=None):
        if self.camera_heading_projection is None:
            return self(lift(features, depth_gate=depth_gate))
        return self(*lift(features, camera_body_views=True, depth_gate=depth_gate))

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
    def __init__(self, cfg, calibration, weights=None, train_rotations=False, lift_variant='fixed',
                 bev_attention=False, proposal_attention=False, heavy_proposal_head=False, heavy_region_route=False,
                 heavy_region_refinement=False, heavy_route_v2=False, heavy_center_refinement=False,
                 heavy_joint_readout=False, native_camera_coverage=False):
        super().__init__()
        self.cfg = cfg.validate()
        if lift_variant not in LIFT_VARIANTS or (lift_variant == 'stride4' and cfg.backbone != 'yolox_tiny'):
            raise ValueError('Unsupported near24 lift variant for this encoder')
        self.lift_variant = lift_variant
        self.feature_stride = 4 if lift_variant == 'stride4' else 8
        if heavy_region_refinement and (not heavy_region_route or self.feature_stride != 8):
            raise ValueError('Heavy region refinement requires a routed stride-8 model')
        if heavy_route_v2 and not heavy_region_route:
            raise ValueError('Heavy route v2 requires heavy region routing')
        if heavy_center_refinement and not heavy_route_v2:
            raise ValueError('Heavy center refinement requires the v2 route')
        if heavy_joint_readout and not heavy_center_refinement:
            raise ValueError('Heavy joint readout requires center refinement')
        self.heavy_joint_readout = heavy_joint_readout
        self.heavy_center_refinement = heavy_center_refinement
        self.heavy_region_refinement = heavy_region_refinement
        self.heavy_route_v2 = heavy_route_v2
        self.heavy_gate_floor = (0., 0.)
        self.heavy_score_floor = None
        self.heavy_dense_subtype_weight = 0.
        self.native_camera_coverage = native_camera_coverage
        self.heavy_bus_proposal_quota = 0
        self.heavy_center_guard = False
        self.depth_gate = DepthGate(cfg.feature_channels) if lift_variant == 'depth' else None
        self.image_encoder = ImageEncoder(cfg, weights, feature_stride=self.feature_stride)
        self.lift = self.new_lift(calibration)
        self.rotated = nn.ModuleDict({
            str(angle): self.new_lift(calibration, angle)
            for angle in (ROTATION_ANGLES if train_rotations else ())
        })
        if heavy_region_route and not heavy_proposal_head:
            raise ValueError('Heavy region routing requires the dedicated proposal head')
        appearance_channels = self.lift.heavy_appearance.output_channels if self.heavy_region_refinement else 0
        self.head = Near24Head(cfg, bev_attention, proposal_attention, heavy_proposal_head, heavy_region_route,
                               appearance_channels=appearance_channels, heavy_route_v2=heavy_route_v2,
                               heavy_center_refinement=heavy_center_refinement,
                               heavy_joint_readout=heavy_joint_readout)

    def new_lift(self, calibration, angle=0):
        lift = ReferenceLift(self.cfg, calibration, angle, feature_stride=self.feature_stride,
                             depth=self.depth_gate is not None)
        if self.heavy_region_refinement:
            lift.heavy_appearance = HeavyAppearanceSampler(self.cfg, calibration)
        return lift

    def _heavy_region_appearance(self, features, regions, rotation, lift, alternate_lift, alternate_indices):
        if not self.heavy_region_refinement:
            return None
        if not alternate_indices:
            return lift.heavy_appearance(features, regions, rotation)
        if len(alternate_indices) == len(regions):
            return alternate_lift.heavy_appearance(features, regions, rotation)
        regular = [i for i in range(len(regions)) if i not in alternate_indices]
        appearance = [None] * len(regions)
        for sampler, indices in ((lift.heavy_appearance, regular),
                                 (alternate_lift.heavy_appearance, list(alternate_indices))):
            values = sampler(features[indices], [regions[i] for i in indices], rotation)
            for index, value in zip(indices, values):
                appearance[index] = value
        return appearance

    def load_fixed_lift_weights(self, weights):
        expected = {'fixed': [], 'depth': ['depth_gate.weight'],
                    'stride4': ['image_encoder.fine_adapter.weight']}[self.lift_variant]
        if self.head.context_gate is not None:
            expected += ['head.context_gate.' + key for key in self.head.context_gate.state_dict()]
        if self.head.heavy_proposals is not None:
            # PyTorch initializes BatchNorm counters when a checkpoint predates the module.
            expected += ['head.heavy_proposals.' + key for key in self.head.heavy_proposals.state_dict()
                         if not key.endswith('num_batches_tracked')]
        if self.head.heavy_region is not None:
            expected += ['head.heavy_region.' + key for key in self.head.heavy_region.state_dict()]
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if set(missing) != set(expected) or unexpected:
            raise ValueError(f'Unexpected checkpoint parameters, missing {missing}, unexpected {unexpected}')

    def forward(self, images, rotation=0, pixel_jitter=0., camera_dropout=0.,
                alternate_lift=None, alternate_indices=(), region_targets=None):
        b, views, _, h, w = images.shape
        # The native loader explicitly zeros unavailable views after normalization.
        available = images.flatten(2).ne(0).any(dim=2)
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
            available = available & keep
        features = features * available[:, :, None, None, None]
        if rotation and not self.training:
            raise ValueError('Metric rotation is a training augmentation')
        lift = self.rotated[str(rotation)] if rotation else self.lift
        with torch.autocast(device_type=features.device.type, enabled=False):
            use_body = self.head.camera_heading_projection is not None
            features = features.float()
            options = dict(camera_body_views=use_body, depth_gate=self.depth_gate)
            if not alternate_indices:
                projected = lift(features, **options)
            elif len(alternate_indices) == b:
                projected = alternate_lift(features, **options)
            else:
                regular_indices = [index for index in range(b) if index not in alternate_indices]
                order = features.new_tensor(regular_indices + list(alternate_indices),
                                            dtype=torch.long).argsort()
                regular = lift(features[regular_indices], **options)
                alternate = alternate_lift(features[list(alternate_indices)], **options)
                if use_body:
                    projected = (
                        torch.cat((regular[0], alternate[0]))[order],
                        tuple(torch.cat(pair)[order] for pair in zip(regular[1], alternate[1])),
                    )
                else:
                    projected = torch.cat((regular, alternate))[order]
            inputs = projected if use_body else (projected,)
        result = self.head(*inputs)
        routed = self.head.heavy_region is not None
        outputs = result[0] if routed else result
        if self.native_camera_coverage:
            visible = lift.weights.sum((0, 1)) > 0
            if not self.training:
                outputs = (*outputs[:7], outputs[7].masked_fill(~visible, -40.))
        if not routed:
            return outputs
        _, shared, heavy = result
        if self.native_camera_coverage:
            heavy = torch.cat((heavy[:, :1].masked_fill(~visible, -40.), heavy[:, 1:]), dim=1)
        top_k = HEAVY_ROUTE_V2_TOP_K if self.heavy_route_v2 else HEAVY_ROUTE_TOP_K
        fuse_subtypes = self.heavy_route_v2 and not self.training and self.heavy_dense_subtype_weight > 0.
        with torch.no_grad():
            decoded = heavy_route_candidates(outputs, heavy, self.cfg, max_candidates=top_k,
                                             return_dense_subtype=fuse_subtypes, bus_quota=self.heavy_bus_proposal_quota)
        candidates, dense_subtype = decoded if fuse_subtypes else (decoded, None)
        center_training = ()
        corrected_sources = None
        if self.heavy_center_refinement:
            raw_candidates = candidates
            refiner = self.head.heavy_region
            if self.training:
                from .near24_heavy_route_v2_training import center_refinement_samples

                samples, targets = center_refinement_samples(candidates, region_targets, self.cfg)
                center_training = (refiner.center_shifts(shared, samples, self.cfg), targets)
            corrected, kept = [], []
            with torch.no_grad():
                for frame, shift in zip(candidates, refiner.center_shifts(shared, candidates, self.cfg)):
                    frame = frame.clone()
                    frame[:, :2] += shift
                    keep = in_bev_range(frame, self.cfg)
                    if self.heavy_joint_readout:
                        keep &= shift.norm(dim=1) > .02
                    corrected.append(frame[keep])
                    kept.append(keep)
            candidates = corrected
            if self.heavy_joint_readout:
                candidates = [torch.cat(pair) for pair in zip(raw_candidates, corrected)]
                corrected_sources = [keep.nonzero(as_tuple=True)[0] for keep in kept]
            if dense_subtype is not None:
                dense_subtype = [scores[keep] for scores, keep in zip(dense_subtype, kept)]
        if self.training:
            if self.heavy_route_v2:
                from .near24_heavy_route_v2_training import heavy_route_v2_training_samples

                regions, supervision = heavy_route_v2_training_samples(candidates, region_targets, self.cfg)
                appearance = self._heavy_region_appearance(features, regions, rotation, lift, alternate_lift,
                                                            alternate_indices)
                logits = self.head.heavy_region(shared, regions, self.cfg, appearance=appearance)
                return (*outputs, (logits, supervision, *center_training))
            from .near24_heavy_region_training import heavy_region_training_samples

            regions, labels = heavy_region_training_samples(candidates, region_targets, self.cfg)
            appearance = self._heavy_region_appearance(features, regions, rotation, lift, alternate_lift,
                                                        alternate_indices)
            if self.heavy_region_refinement:
                from .near24_heavy_quality import heavy_quality_targets

                logits, quality = self.head.heavy_region(shared, regions, self.cfg, appearance=appearance,
                                                         return_quality=True)
                targets = heavy_quality_targets(regions, labels, region_targets)
                return (*outputs, (logits, labels, quality, targets))
            return (*outputs, (self.head.heavy_region(shared, regions, self.cfg), labels))
        appearance = self._heavy_region_appearance(features, candidates, rotation, lift, alternate_lift,
                                                    alternate_indices)
        routed = classify_heavy_candidates(shared, candidates, self.head.heavy_region, self.cfg,
                                           appearance=appearance, gate_floor=self.heavy_gate_floor,
                                           dense_subtype=dense_subtype,
                                           dense_subtype_weight=self.heavy_dense_subtype_weight,
                                           corrected_sources=corrected_sources)
        if corrected_sources is not None:
            routed, candidates = routed
        packed = [torch.stack([F.pad(boxes, (0, 0, 0, top_k - len(boxes)))
                               for boxes in group]) for group in (routed, candidates)]
        if self.heavy_center_refinement or self.heavy_score_floor is not None:
            packed.append(features.new_tensor(self.heavy_score_floor or (0., 0.), dtype=torch.float32))
        if self.heavy_center_refinement:
            packed.append(torch.stack([F.pad(frame, (0, 0, 0, top_k - len(frame)))
                                       for frame in raw_candidates]))
        if self.heavy_center_guard:
            packed.append(features.new_ones((), dtype=torch.bool))
        return (*outputs, *packed)


class Near24Export(nn.Module):
    """Four fixed BGR255 images through encoder, lift and heads in one graph."""

    def __init__(self, model, calibration):
        super().__init__()
        if model.head.heavy_region is not None:
            raise ValueError('Heavy region routing requires the PyTorch decoder')
        self.image_encoder = model.image_encoder
        self.depth_gate = model.depth_gate
        self.lift = PackedLift(model.cfg, calibration, feature_stride=model.feature_stride,
                               depth=self.depth_gate is not None)
        self.head = model.head

    def forward(self, image_F, image_R, image_SL, image_SR):
        features = [self.image_encoder(image) for image in (image_F, image_R, image_SL, image_SR)]
        return self.head.forward_lift(self.lift, features, self.depth_gate)


def assemble_outputs(outputs):
    cls, offset, z, size, axis, quality, front, obj = outputs[:8]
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


def apply_heavy_score_floor(boxes, floors):
    """Apply calibrated class thresholds after suppression and base merging."""
    for frame in boxes:
        truck = (frame[:, 7] == 3) & (frame[:, 8] <= floors[0])
        bus = (frame[:, 7] == 5) & (frame[:, 8] <= floors[1])
        yield frame[~(truck | bus)]


def decode_near24(outputs, cfg, score_floor=.01, *, apply_heavy_calibration=True):
    decoded = decode_detections(assemble_outputs(outputs), cfg, score_threshold=score_floor,
                                return_heading_confidence=True)
    if len(outputs) > 8:
        decoded = merge_heavy_route(decoded, outputs[8], cfg, score_floor=score_floor,
                                   center_guard=len(outputs) > 12 and bool(outputs[12]))
    if len(outputs) > 10 and apply_heavy_calibration:
        decoded = list(apply_heavy_score_floor(decoded, outputs[10]))
    return decoded


def load_checkpoint(path, calibration, allow_smoke=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('architecture') not in (ARCHITECTURE, CAMERA_FRONT_ARCHITECTURE) or tuple(state.get('classes', ())) != CLASSES:
        raise ValueError('Expected a versioned near24 checkpoint with the six-class taxonomy')
    if state['partial_smoke_only'] and not allow_smoke:
        raise ValueError('A smoke checkpoint needs explicit opt-in and cannot qualify a deployment')
    if sha256(calibration) != state['provenance']['canonical_calibration_sha256']:
        raise ValueError('Canonical calibration differs from the checkpoint')
    schedule = state.get('schedule', {})
    model = Near24Network(Near24Config(**state['config']), calibration,
                          lift_variant=schedule.get('lift_variant', 'fixed'),
                          bev_attention=schedule.get('bev_attention', False),
                          proposal_attention=schedule.get('proposal_attention', False),
                          heavy_proposal_head=schedule.get('heavy_proposal_head', False),
                          heavy_region_route=schedule.get('heavy_region_route', False),
                          heavy_region_refinement=schedule.get('heavy_region_refinement', False),
                          heavy_route_v2=schedule.get('heavy_route_v2', False),
                          heavy_center_refinement=schedule.get('heavy_center_refinement', False),
                          heavy_joint_readout=schedule.get('heavy_joint_readout', False),
                          native_camera_coverage=schedule.get('kitti360', False))
    if state['architecture'] == CAMERA_FRONT_ARCHITECTURE:
        model.head.enable_camera_heading_probe(0, zero_new=True)
    model.load_state_dict(state['model'], strict=True)
    if model.heavy_route_v2:
        floor = tuple(float(value) for value in state.get('heavy_gate_floor', (0., 0.)))
        if len(floor) != 2 or not all(0. <= value <= 1. for value in floor):
            raise ValueError('Expected truck and bus gate thresholds in [0,1]')
        model.heavy_gate_floor = floor
        score_floor = state.get('heavy_score_floor')
        if score_floor is not None:
            score_floor = tuple(float(value) for value in score_floor)
            if len(score_floor) != 2 or not all(0. <= value <= 1. for value in score_floor):
                raise ValueError('Expected truck and bus score thresholds in [0,1]')
            if any(floor):
                raise ValueError('A calibrated score requires the v2 foreground gate to be open')
            model.heavy_score_floor = score_floor
        weight = float(state.get('heavy_dense_subtype_weight', 0.))
        if not math.isfinite(weight) or weight < 0.:
            raise ValueError('Expected a finite nonnegative weight for dense subtype fusion')
        if model.heavy_joint_readout and (weight or any(floor)):
            raise ValueError('Joint heavy scoring uses its own class logits with no foreground cutoff')
        model.heavy_dense_subtype_weight = weight
        model.heavy_center_guard = bool(schedule.get('heavy_center_guard', False))
        quota = schedule.get('heavy_bus_proposal_quota', 0)
        if (model.heavy_center_guard or quota) and not model.heavy_joint_readout:
            raise ValueError('Center-gated suppression and bus proposal quotas require joint heavy scoring')
        if not isinstance(quota, int) or not 0 <= quota < HEAVY_ROUTE_V2_TOP_K:
            raise ValueError('Bus proposal quota must be smaller than the heavy proposal cap')
        model.heavy_bus_proposal_quota = quota
    return model.eval(), state
