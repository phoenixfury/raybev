#!/usr/bin/env python3
"""Train RayBEV Lite near24 from reviewed ROSA labels with optional single-node DDP."""

import argparse
from dataclasses import asdict, replace
from datetime import timedelta
from itertools import islice
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from raybev.canonical_warp import CANONICAL_WARP_VERSION
from raybev.config import CLASSES
from raybev.detection import decode_detections, make_targets
from raybev.geometry import load_cameras
from raybev.model import FixedStatsBatchNorm2d
from raybev.near24 import (ARCHITECTURE, CAMERA_FRONT_ARCHITECTURE, BACKBONES, LIFT_VARIANTS, ROTATION_ANGLES, Near24Config, Near24Network,
                           apply_heavy_score_floor, assemble_outputs, decode_near24, load_checkpoint, near24_loss)
from raybev.near24_fresh_heading import (balanced_facing_weights, gt_center_heading_counts,
                                         verified_heading_loss, heading_recovery_gates, load_mined_heading_weights)
from raybev.near24_camera_teacher import camera_teacher_loss, corroborated_facing, load_camera_teacher
from raybev.near24_centers import neighborhood_loss, neighborhood_targets
from raybev.near24_heavy_region_training import heavy_region_classification_loss
from raybev.near24_heavy_quality import heavy_quality_loss
from raybev.near24_heavy_protocol import (calibrate_heavy_scores, exact_kitti360_heavy_report, heavy_matched_fp_report,
                                         heavy_motion_facing, split_heavy_calibration)
from raybev.near24_heavy_route_v2_training import (center_refinement_loss, heavy_route_v2_dense_loss,
                                                   heavy_route_v2_region_loss)
from raybev.near24_heading_focus import (HeadingViewSampler, corrupt_side_views, focused_selection, freeze_for_heading,
                                         heading_modules, heading_train_mode, heading_view_report, load_heading_evidence)
from raybev.near24_lift import rotate_boxes
from raybev.near24_metrics import (center_precision_sweep, evaluate_near24, footprint_boundary,
                                  heavy_proposal_recall, selection_key, track_keys)
from raybev.near24_polarity import (camera_polarity_loss, load_camera_polarity_views,
                                   freeze_for_camera_front, load_polarity_targets, polarity_loss,
                                   polarity_trial_gates, validate_camera_front_board_probe,
                                   verify_camera_front_frozen)
from raybev.near24_training import (DiverseNear24Sampler, Kitti360HeavySampler, TRAIN_STATISTICS, annotation_weights,
                                    center_view_indices, checked_revision, heavy_center_objectness, heavy_proposal_loss,
                                    lidar_supported_centers, revised_config)
from raybev.rosa_dataset import RosaCombinedDataset, collate_samples, load_annotations
from raybev.sparse_training import TrackBalancedSampler
from raybev.training import fit_training_config
from raybev.yolo26 import sha256
from report_near24 import duration, write_report
from train_combined_rosa_ddp import (ExactEvalSampler, Progress, create_grad_scaler, cuda_autocast,
                                     save_checkpoint)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'train-ann', 'val-ann', 'source-calibration', 'canonical-calibration', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--kitti360-transfer', type=Path,
                        help='Transfer compatible pretrained KITTI-360 tensors into the native RayBEV recipe')
    parser.add_argument('--kitti360', action='store_true', help='Train from staged native KITTI-360 images and BASELINK labels')
    parser.add_argument('--kitti360-heavy-repair', action='store_true',
                        help='Bound heavy replay and select checkpoints using track-supported heavy metrics')
    parser.add_argument('--backbone', choices=BACKBONES, default='yolox_tiny')
    parser.add_argument('--resolution', type=float, choices=(.20, .25), default=.20)
    parser.add_argument('--lift-variant', choices=LIFT_VARIANTS, default='fixed')
    parser.add_argument('--bev-attention', action='store_true',
                        help='Fine-tune a coarse spatial gate from the trained center-neighborhood checkpoint')
    parser.add_argument('--attention-lr-mult', type=float, default=1.)
    parser.add_argument('--attention-supervision', type=float, default=0.)
    parser.add_argument('--proposal-attention', action='store_true',
                        help='Rank individual BEV proposals with a supervised quality-logit correction')
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument('--backbone-weights', type=Path)
    initialization.add_argument('--init-checkpoint', type=Path, help='Load trained model weights with a fresh optimizer')
    initialization.add_argument('--resume', type=Path, help='Resume from last.pt in the same run directory')
    initialization.add_argument('--random-init', action='store_true', help='Explicit ablation or CPU smoke')
    parser.add_argument('--resume-repartition', action='store_true',
                        help='Resume camera-front training with a different rank count and the same global batch')
    parser.add_argument('--train-extension', type=Path,
                        help='Manifest for appending one calibrated TRAIN sequence to a pinned run')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=2, help='Batch per GPU')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2.e-4)
    parser.add_argument('--encoder-lr-mult', type=float, default=.1)
    parser.add_argument('--facing-margin-weight', type=float, default=0.)
    parser.add_argument('--annotation-revision', type=Path,
                        help='Verified TRAIN label revision linked to the source checkpoint')
    parser.add_argument('--diverse-heavy-sampling', action='store_true')
    parser.add_argument('--heavy-objectness-multiplier', type=float, default=1.)
    parser.add_argument('--heavy-lidar-audit', type=Path,
                        help='TRAIN LiDAR audit for a truck/bus proposal fine-tune')
    parser.add_argument('--heavy-proposal-head', action='store_true',
                        help='Train a shared truck/bus proposal branch and a separate subtype readout')
    parser.add_argument('--heavy-region-route', action='store_true',
                        help='Route independent heavy proposals through a box-region classifier')
    parser.add_argument('--heavy-region-refinement', action='store_true',
                        help='Add calibrated multi-view appearance and localization-quality scoring')
    parser.add_argument('--heavy-route-v2', action='store_true',
                        help='Train heavy dimensions, center ranking, and a calibrated foreground gate')
    parser.add_argument('--heavy-center-refinement', action='store_true',
                        help='Recenter heavy proposals with a learned BEV region correction')
    parser.add_argument('--heavy-joint-readout', action='store_true',
                        help='Fit direct localized truck/bus scores and choose the best center per peak')
    parser.add_argument('--heavy-center-guard', action='store_true',
                        help='Require nearby centers for heavy same-class suppression')
    parser.add_argument('--heavy-bus-proposal-quota', type=int, default=0,
                        help='Reserve heavy proposal slots using dense bus probabilities')
    parser.add_argument('--heavy-dense-subtype-weight', type=float, default=0.,
                        help='Optional dense logit prior for the routed truck/bus classifier')
    parser.add_argument('--center-view-manifest', type=Path)
    parser.add_argument('--center-view-probability', type=float, default=0.)
    parser.add_argument('--center-neighborhood', action='store_true',
                        help='Train metric offsets and proposal ranking on axial center neighbors')
    parser.add_argument('--heading-evidence', type=Path)
    parser.add_argument('--late-bev', action='store_true')
    parser.add_argument('--heading-finetune', action='store_true')
    parser.add_argument('--camera-heading-teacher', type=Path)
    parser.add_argument('--front-rear-evidence', type=Path, nargs=3, metavar=('MANIFEST', 'VOTES', 'CAPTURE'),
                        help='Keep signed vehicle supervision only for verified TRAIN front/rear crop evidence')
    parser.add_argument('--polarity-targets', type=Path)
    parser.add_argument('--polarity-reference', type=Path)
    parser.add_argument('--polarity-baseline', type=Path)
    parser.add_argument('--polarity-camera-cues', action='store_true')
    parser.add_argument('--fresh-heading-baseline', type=Path,
                        help='Pinned validation baseline for a fresh camera-front detector')
    parser.add_argument('--mined-heading-targets', type=Path,
                        help='Use hard verified forward examples mined from the recovery seed on TRAIN')
    parser.add_argument('--heading-recovery-reference', type=Path,
                        help='Epoch-20 control metrics for a matched camera-front fine-tune')
    parser.add_argument('--fresh-heading-targets', type=Path,
                        help='Use appearance-corroborated TRAIN car direction labels and balance their loss')
    parser.add_argument('--camera-front-full-network', action='store_true')
    parser.add_argument('--camera-front-board-result', type=Path,
                        help='Native result directory from the packaged per-camera front probe')
    parser.add_argument('--verified-facing-weight', type=float, default=0.)
    parser.add_argument('--side-corruption-probability', type=float, default=0.)
    parser.add_argument('--rotation-probability', type=float, default=.5)
    parser.add_argument('--feature-jitter-pixels', type=float, default=1.5)
    parser.add_argument('--camera-dropout', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--max-train-batches', type=int, help='Smoke only')
    parser.add_argument('--max-val-batches', type=int, help='Smoke only')
    parser.add_argument('--progress', choices=('auto', 'always', 'off'), default='auto')
    parser.add_argument('--terminal-only', action='store_true',
                        help='Keep progress and epoch metrics in the terminal and save checkpoints')
    args = parser.parse_args()
    if not math.isfinite(args.facing_margin_weight) or args.facing_margin_weight < 0:
        parser.error('Facing margin weight must be finite and nonnegative')
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or min(args.lr, args.encoder_lr_mult) <= 0:
        parser.error('Invalid training settings')
    if (not 0 <= args.rotation_probability <= 1 or not 0 <= args.camera_dropout <= 1 or
            not math.isfinite(args.feature_jitter_pixels) or args.feature_jitter_pixels < 0):
        parser.error('Invalid augmentation settings')
    if any(limit is not None and limit < 1 for limit in (args.max_train_batches, args.max_val_batches)):
        parser.error('Smoke limits must be positive')
    if not math.isfinite(args.heavy_objectness_multiplier) or args.heavy_objectness_multiplier < 1.:
        parser.error("Heavy objectness multiplier must be finite and at least one")
    if not 0. <= args.center_view_probability <= 1. or (
            args.center_view_probability and not args.center_view_manifest):
        parser.error('A probability in [0, 1] and audited TRAIN manifest are required for center moves')
    if args.center_neighborhood and (args.center_view_probability or args.heading_evidence or args.polarity_targets):
        parser.error('Center neighborhood training requires the regular detector objective and unmoved centers')
    if (not math.isfinite(args.verified_facing_weight) or args.verified_facing_weight < 0. or
            not 0. <= args.side_corruption_probability <= 1.):
        parser.error('Invalid heading weight or side-view corruption probability')
    if (args.verified_facing_weight or args.side_corruption_probability) and not args.heading_evidence:
        parser.error('These heading options require a TRAIN evidence manifest')
    polarity_inputs = (args.polarity_targets, args.polarity_reference, args.polarity_baseline)
    if (any(polarity_inputs) or args.polarity_camera_cues) and not all(polarity_inputs):
        parser.error('Polarity retraining requires targets, a frozen reference and its pinned validation baseline')
    if args.polarity_targets and (args.backbone != 'yolox_tiny' or not (args.init_checkpoint or args.resume)):
        parser.error('Polarity retraining requires YOLOX Tiny and trained initialization or resume')
    if args.polarity_targets and (args.heading_evidence or args.center_view_manifest or args.rotation_probability
                                 or args.feature_jitter_pixels or args.camera_dropout):
        parser.error('Polarity retraining uses the same canonical inputs for the student and reference')
    if args.camera_front_full_network and not (args.camera_front_board_result and args.polarity_camera_cues):
        parser.error('Full-network camera-front training requires the board result and camera cues')
    fresh = args.fresh_heading_baseline is not None
    recovery = args.heading_recovery_reference is not None
    if (not math.isfinite(args.attention_lr_mult) or args.attention_lr_mult <= 0
            or not math.isfinite(args.attention_supervision) or args.attention_supervision < 0
            or (not args.bev_attention and (args.attention_lr_mult != 1. or args.attention_supervision))):
        parser.error('Attention training options require --bev-attention and finite, valid weights')
    if args.proposal_attention and not (args.bev_attention and args.attention_supervision):
        parser.error('Proposal attention requires --bev-attention and a positive --attention-supervision')
    if args.train_extension and not (recovery and args.annotation_revision):
        parser.error('A TRAIN extension requires the pinned recovery reference and annotation revision')
    if args.mined_heading_targets and not (recovery and args.fresh_heading_targets):
        parser.error('Mined heading targets require heading recovery and verified TRAIN evidence')
    if recovery and not (fresh and (args.init_checkpoint or args.resume)):
        parser.error('Heading recovery needs the camera-front baseline and trained initialization or resume')
    if args.front_rear_evidence and (not recovery or args.fresh_heading_targets):
        parser.error('Front/rear crop evidence requires the pinned recovery run and its own heading objective')
    if args.lift_variant != 'fixed' and (not recovery or not args.center_neighborhood or args.front_rear_evidence):
        parser.error('Lift ablations require the pinned center-neighborhood training recipe')
    args.center_parent = bool(args.bev_attention or args.heavy_lidar_audit)
    if args.center_parent and (not recovery or not args.train_extension or not args.center_neighborhood
                               or args.lift_variant != 'fixed' or args.fresh_heading_targets):
        parser.error('This fine-tune requires the center-neighborhood checkpoint and its original TRAIN extension')
    if args.heavy_lidar_audit and (args.bev_attention or args.front_rear_evidence or args.heavy_objectness_multiplier != 1.):
        parser.error('The LiDAR-backed truck/bus objective uses its own sampling and objectness weighting')
    if args.kitti360_transfer and (args.kitti360 or not args.center_parent
                                  or not args.heavy_center_refinement
                                  or not (args.init_checkpoint or args.resume)):
        parser.error('KITTI-360 transfer requires the native center-refinement recipe and a warm start or resume')
    if args.kitti360_heavy_repair and not (args.kitti360 and args.heavy_route_v2):
        parser.error('--kitti360-heavy-repair requires --kitti360 and --heavy-route-v2')
    kitti_init = args.random_init or args.resume or (args.kitti360_heavy_repair and args.init_checkpoint)
    if args.kitti360 and (not kitti_init or args.center_parent
                         or args.annotation_revision or args.train_extension or args.heavy_region_refinement):
        parser.error('KITTI-360 uses its native pose/calibration and fresh initialization or resume')
    args.train_heavy = bool(args.heavy_lidar_audit or (args.kitti360 and args.heavy_proposal_head))
    if args.heavy_proposal_head and not args.train_heavy:
        parser.error('The heavy proposal head requires --heavy-lidar-audit')
    if args.heavy_region_route and not args.heavy_proposal_head:
        parser.error('Heavy region routing requires --heavy-proposal-head')
    if args.heavy_region_refinement and not args.heavy_region_route:
        parser.error('Heavy region refinement requires --heavy-region-route')
    if args.heavy_route_v2 and (not args.heavy_region_route or args.heavy_region_refinement or not args.center_neighborhood):
        parser.error('--heavy-route-v2 requires --heavy-region-route and --center-neighborhood, and replaces --heavy-region-refinement')
    if args.heavy_center_refinement and not args.heavy_route_v2:
        parser.error('--heavy-center-refinement requires --heavy-route-v2')
    if args.heavy_joint_readout and (not args.heavy_center_refinement or args.heavy_dense_subtype_weight):
        parser.error('--heavy-joint-readout requires center refinement and supplies its own subtype scores')
    if ((args.heavy_center_guard or args.heavy_bus_proposal_quota) and not args.heavy_joint_readout
            or not 0 <= args.heavy_bus_proposal_quota < 32):
        parser.error('Heavy center guard and a bus quota below 32 require --heavy-joint-readout')
    if (not math.isfinite(args.heavy_dense_subtype_weight) or args.heavy_dense_subtype_weight < 0.
            or (args.heavy_dense_subtype_weight and not args.heavy_route_v2)):
        parser.error('A nonnegative dense subtype prior is available only for --heavy-route-v2')
    if args.fresh_heading_targets and not fresh:
        parser.error('--fresh-heading-targets requires --fresh-heading-baseline')
    if fresh and (args.backbone != 'yolox_tiny' or not (args.camera_front_board_result or args.center_parent) or
                  not (args.backbone_weights or args.resume or recovery) or args.polarity_targets or
                  args.heading_evidence or args.center_view_manifest):
        parser.error('Fresh heading training requires the board probe and YOLOX encoder weights or a matching resume')
    if args.camera_front_board_result and not fresh and (not args.polarity_targets or
                                         (args.polarity_camera_cues and not args.camera_front_full_network)):
        parser.error('The camera-front branch requires polarity targets and uses branch-only supervision')
    if args.camera_heading_teacher and not args.heading_finetune:
        parser.error('Camera heading distillation requires heading fine-tuning')
    if args.heading_finetune and (not args.heading_evidence or args.backbone != 'yolox_tiny' or args.late_bev):
        parser.error('Heading fine-tuning requires YOLOX Tiny and heading evidence')
    if args.heading_evidence and not (args.init_checkpoint or args.resume):
        parser.error('Heading-only training requires trained initialization or a matching resume')
    if args.annotation_revision and not (args.init_checkpoint or args.resume or fresh):
        parser.error('An annotation revision requires a trained initialization or resume')
    if args.resume_repartition and not (args.resume and args.camera_front_full_network):
        parser.error('--resume-repartition requires --resume and --camera-front-full-network')
    if args.resume is not None:
        if args.resume.resolve() != (args.out / 'last.pt').resolve():
            parser.error('--resume must point to last.pt under --out')
    elif args.out.exists():
        parser.error(f'Choose a new output directory: {args.out}')
    return args


def resume_schedule_matches(saved, requested, *, repartition=False):
    if saved == requested:
        return True
    if not repartition or saved['world_size'] == requested['world_size']:
        return False
    saved_batch = saved['world_size'] * saved['batch_size']
    return (saved_batch == requested['world_size'] * requested['batch_size'] and
            dict(saved, world_size=requested['world_size'], batch_size=requested['batch_size']) == requested)


def build_datasets(args, cfg, extension=None):
    options = dict(root=args.root, calibration=args.source_calibration, canonical_calibration=args.canonical_calibration,
                   cfg=cfg, expected_size=(cfg.image_width, cfg.image_height), strict_size=False)
    if args.kitti360:
        cameras = load_cameras(args.source_calibration)
        if sha256(args.canonical_calibration) != sha256(args.source_calibration):
            raise ValueError('Use the same native KITTI-360 calibration for both dataset and lift')
        options.update(box_frame='BASELINK', canonical_calibration=None,
                       native_image_sizes={camera.name: (camera.width, camera.height) for camera in cameras})
    train_ann = args.train_ann.resolve() if args.train_ann.is_file() else args.train_ann
    val_ann = args.val_ann.resolve() if args.val_ann.is_file() else args.val_ann
    sequence_calibration = (
        {extension['sequence']: (extension['source_calibration'], extension['canonical_calibration'])}
        if extension else None)
    train = RosaCombinedDataset(ann_file=train_ann, augment=True,
                                sequence_calibration=sequence_calibration, **options)
    val = RosaCombinedDataset(ann_file=val_ann, **options)
    tokens = {}
    for split, dataset in (('train', train), ('val', val)):
        tokens[split] = [str(row['token']) for row in dataset.rows]
        if (not tokens[split] or len(set(tokens[split])) != len(dataset) or
                any(row['metainfo'].get('temporal_split') != split for row in dataset.rows)):
            raise ValueError(f'Require unique frame tokens and the declared {split} split')
    if set(tokens['train']).intersection(tokens['val']):
        raise ValueError('TRAIN and VAL frame tokens overlap')
    return train, val, tokens['val']


def checked_extension(extension, dataset, provenance, revision_path):
    """Confirm an append-only TRAIN change against the pinned checkpoint inputs."""
    source = Path(extension['base_train_annotation'])
    baseline = load_annotations(source)['data_list']
    regular, additional = [], []
    for row in dataset.rows:
        group = additional if row['metainfo']['sequence_id'] == extension['sequence'] else regular
        group.append(row)
    if (not additional or len(regular) != len(baseline) or
            any(pickle.dumps(a, protocol=4) != pickle.dumps(b, protocol=4)
                for a, b in zip(regular, baseline))):
        raise ValueError('TRAIN extension must preserve every original training row')
    original_provenance = dict(provenance, train_annotations_sha256=sha256(source))
    revision = checked_revision(revision_path, original_provenance)
    original_provenance['near24_revision_sha256'] = sha256(revision_path)
    return original_provenance, revision, {str(row['token']) for row in additional}


def setup_distributed(allow_cpu):
    rank, world, local = (int(os.environ.get(name, fallback)) for name, fallback in
                          (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')))
    if torch.cuda.is_available():
        if local >= torch.cuda.device_count():
            raise RuntimeError(f'Rank {local} exceeds visible CUDA devices. Set NPROC_PER_NODE to match.')
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
    elif allow_cpu:
        device = torch.device('cpu')
    else:
        raise RuntimeError('CUDA unavailable. Use --allow-cpu for a CPU smoke run.')
    if world > 1:
        backend = 'nccl' if device.type == 'cuda' else 'gloo'
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    return rank, world, local, device


def configure_tensor_sharing(_worker=None):
    torch.multiprocessing.set_sharing_strategy('file_system')


@torch.inference_mode()
def heavy_calibration_records(model, loader, device, limit):
    model.eval()
    result = []
    for images, boxes, _ in islice(loader, limit):
        outputs = model(images.to(device, non_blocking=True))
        decoded = decode_near24(tuple(x.cpu() for x in outputs), model.cfg, apply_heavy_calibration=False)
        result.extend((prediction.numpy(), truth.numpy()) for prediction, truth in zip(decoded, boxes))
    return result


def epoch_batches(model, wrapped, loader, cfg, optimizer, scaler, device, args, training, epoch, primary,
                  history, train_seconds=None, facing_by_token=None, center_views=None, heading_data=None,
                  camera_teacher=None, polarity_data=None, polarity_camera=None, car_heading_scale=1.,
                  recovery_weights=None, mined_weight_mass=None, extension_lifts=None, extension_tokens=()):
    started = monotonic()
    model.train(training)
    if polarity_data:
        model.eval()
    if training and heading_data:
        heading_train_mode(model)
        if args.late_bev:
            model.head.shared.train()
    limit = args.max_train_batches if training else args.max_val_batches
    component_names = ('objectness', 'center_classification', 'heavy_classification',
                       'regression', 'quality', 'heading_axis', 'heading_bin', 'facing_margin', 'verified_facing')
    if polarity_data:
        component_names = ('polarity_visual', 'polarity_guard', 'polarity_other', 'polarity_detector_anchor')
        if polarity_camera:
            component_names += ('polarity_camera',)
    if polarity_data and args.camera_front_full_network:
        component_names += ('polarity_detection',)
        detection_cfg = replace(cfg, heading_loss_weight=0.)
    fresh = args.fresh_heading_baseline is not None
    distributed_batch = training and dist.is_initialized() and (fresh or args.kitti360 or bool(polarity_data and args.camera_front_full_network))
    gt_headings = torch.zeros((2, 4), device=device, dtype=torch.long) if fresh and not training else None
    if camera_teacher:
        component_names += ('camera_teacher',)
    use_neighbors = training and args.center_neighborhood
    if use_neighbors:
        component_names += ('neighbor', 'center_rank')
    if training and args.train_heavy:
        if args.heavy_proposal_head:
            component_names += ('heavy_proposal', 'heavy_subtype')
            heavy_scores = []
            heavy_hook = model.head.heavy_proposals.register_forward_hook(
                lambda _module, _inputs, output: heavy_scores.append(output))
        else:
            component_names += ('truck_bus_objectness',)
    if training and args.heavy_route_v2:
        component_names += ('heavy_dense_rank', 'heavy_dimensions', 'heavy_region_gate',
                            'heavy_region_subtype', 'heavy_region_rank', 'heavy_region_quality', 'heavy_match_score')
    elif training and args.heavy_region_route:
        component_names += ('heavy_region_classification',)
    if training and args.heavy_region_refinement:
        component_names += ('heavy_region_quality',)
    if training and args.heavy_center_refinement:
        component_names += ('heavy_center_refinement',)
    if not training and args.train_heavy:
        proposal_cfg = replace(cfg, num_classes=1, max_detections=300, quality_score_power=0.)
    attention_scores = []
    capture_attention = args.attention_supervision and (training or not args.proposal_attention)
    if capture_attention:
        gate_hook = model.head.context_gate.score.register_forward_hook(
            lambda _module, _inputs, output: attention_scores.append(output))
    if args.proposal_attention and training:
        component_names += ('attention_rank', 'quality_correction_magnitude')
    elif capture_attention:
        component_names += ('gate_object_gain', 'gate_background_gain')
        if training:
            component_names += ('attention_supervision',)
    totals = torch.zeros(4 + len(component_names), device=device, dtype=torch.float64)
    predictions = []
    phase = 'near24 train' if training else 'near24 validation'
    progress = Progress(phase, epoch, args.epochs, min(len(loader), limit or len(loader)),
                        args.progress, 50) if primary else None
    batches = min(len(loader), limit or len(loader))
    prior_val = [row['validation']['seconds'] for row in history[-3:] if 'seconds' in row['validation']]
    val_estimate = sum(prior_val) / len(prior_val) if prior_val else None
    last_report = started
    center_rng = random.Random(f'{args.seed}:{epoch}:{dist.get_rank() if dist.is_initialized() else 0}')
    weather_rng = random.Random(f'weather:{args.seed}:{epoch}:{dist.get_rank() if dist.is_initialized() else 0}')
    axial = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for batch_number, (images, boxes, tokens) in enumerate(islice(loader, limit), 1):
        rotation = 0
        if training and random.random() < args.rotation_probability:
            rotation = random.choice(ROTATION_ANGLES)
            boxes = [rotate_boxes(box, rotation) for box in boxes]
        images = images.to(device, non_blocking=True)
        priority = None
        if training and heading_data:
            priorities, side_views = heading_data
            if args.side_corruption_probability:
                corrupt_side_views(images, tokens, side_views, weather_rng, args.side_corruption_probability)
            if args.verified_facing_weight:
                priority = [priorities.get(token) for token in tokens]
                if all(weight is None for weight in priority):
                    priority = None
        if training and recovery_weights is not None:
            priority = [recovery_weights.get(token) for token in tokens]
        facing = [facing_by_token.get(token) for token in tokens] if facing_by_token else []
        if all(weight is None for weight in facing):
            facing = None
        moves = None
        if center_views and args.center_view_probability:
            moves = [{index: center_rng.choice(axial) for index in center_views.get(token, ())
                      if center_rng.random() < args.center_view_probability} for token in tokens]
        if polarity_data:
            optimizer.zero_grad(set_to_none=True)
            reference, manifest = polarity_data
            with cuda_autocast(args.amp and device.type == 'cuda'):
                with torch.no_grad():
                    seed_outputs = reference(images)
                outputs = wrapped(images)
            loss, parts = polarity_loss(outputs, seed_outputs, boxes, tokens, manifest, cfg,
                                        full_network=args.camera_front_full_network,
                                        distributed_batch=distributed_batch)
            if args.camera_front_full_network:
                targets = make_targets(boxes, cfg, device, return_class_ids=True)
                detection, _ = near24_loss(outputs, targets, detection_cfg, distributed_batch=distributed_batch)
                loss = loss + .5 * detection
                parts['polarity_detection'] = detection.detach()
            if polarity_camera:
                head, features, views = polarity_camera
                projection = model.head.camera_heading_projection if args.camera_front_full_network else None
                camera = camera_polarity_loss(features.pop(), head, tokens, views, projection,
                                              distributed_batch=distributed_batch)
                loss = loss + .75 * camera
                parts['polarity_camera'] = camera.detach()
        else:
            targets = make_targets(boxes, cfg, device, return_class_ids=True, facing_weights=facing,
                                   center_neighbors=moves, facing_priority=priority)
            if args.kitti360:
                projection = model.rotated[str(rotation)] if rotation else model.lift
                visible = projection.weights.sum((0, 1)) > 0
                targets = (*targets[:4], targets[4] & visible, *targets[5:])
            if use_neighbors:
                targets, neighbors = neighborhood_targets(targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with cuda_autocast(training and args.amp and device.type == 'cuda'):
                    alternate = tuple(index for index, token in enumerate(tokens)
                                      if training and token in extension_tokens)
                    alternate_args = (dict(alternate_lift=extension_lifts[rotation],
                                           alternate_indices=alternate) if alternate else {})
                    if training and args.heavy_region_route:
                        alternate_args['region_targets'] = boxes
                    outputs = (wrapped(images, rotation, args.feature_jitter_pixels, args.camera_dropout,
                                       **alternate_args)
                               if training else model(images))
                if training and args.heavy_region_route:
                    *outputs, region = outputs
                if capture_attention and not args.proposal_attention:
                    score = attention_scores.pop().float()
                    foreground = F.max_pool2d(targets[2].float(), 8).bool()
                    background = ~foreground & ~F.max_pool2d((~targets[4]).float(), 8).bool()
                    gain = score.detach().clamp(0, 2)
                    object_gain = (gain * foreground).sum() / foreground.sum().clamp_min(1)
                    background_gain = (gain * background).sum() / background.sum().clamp_min(1)
                loss, parts = near24_loss(outputs, targets, cfg, args.facing_margin_weight if training else 0.,
                                          args.heavy_objectness_multiplier if training else 1.,
                                          args.verified_facing_weight if training else 0.,
                                          verified_axis=args.late_bev and training,
                                          verified_ungated=args.heading_finetune and training,
                                          distributed_batch=distributed_batch, car_heading_scale=car_heading_scale)
                if training and args.heavy_route_v2:
                    proposal, subtype, rank_loss, dimensions = heavy_route_v2_dense_loss(
                        heavy_scores.pop(), outputs, targets, neighbors, cfg, distributed_batch=distributed_batch)
                    gate, region_subtype, region_rank, quality, match_score = heavy_route_v2_region_loss(
                        *region[:2], distributed_batch=distributed_batch)
                    loss = loss + (.5 * proposal + .25 * subtype + .5 * rank_loss + .5 * dimensions
                                   + .5 * gate + .25 * region_subtype + .5 * region_rank + .5 * quality
                                   + .5 * match_score)
                    parts.update(heavy_proposal=proposal.detach(), heavy_subtype=subtype.detach(),
                                 heavy_dense_rank=rank_loss.detach(), heavy_dimensions=dimensions.detach(),
                                 heavy_region_gate=gate.detach(), heavy_region_subtype=region_subtype.detach(),
                                 heavy_region_rank=region_rank.detach(), heavy_region_quality=quality.detach(),
                                 heavy_match_score=match_score.detach())
                    if args.heavy_center_refinement:
                        correction = center_refinement_loss(*region[2:], distributed_batch=distributed_batch)
                        loss = loss + correction
                        parts['heavy_center_refinement'] = correction.detach()
                elif training and args.heavy_proposal_head:
                    proposal_loss, subtype_loss = heavy_proposal_loss(
                        heavy_scores.pop(), targets, distributed_batch=distributed_batch)
                    loss = loss + .5 * proposal_loss + .25 * subtype_loss
                    parts.update(heavy_proposal=proposal_loss.detach(), heavy_subtype=subtype_loss.detach())
                    if args.heavy_region_route:
                        region_loss = heavy_region_classification_loss(*region[:2],
                                                                       distributed_batch=distributed_batch)
                        loss = loss + .5 * region_loss
                        parts['heavy_region_classification'] = region_loss.detach()
                    if args.heavy_region_refinement:
                        quality_loss = heavy_quality_loss(region[2], region[3], region[1],
                                                          distributed_batch=distributed_batch)
                        loss = loss + .5 * quality_loss
                        parts['heavy_region_quality'] = quality_loss.detach()
                elif training and args.heavy_lidar_audit:
                    heavy_loss = heavy_center_objectness(outputs[7], targets, distributed_batch=distributed_batch)
                    loss = loss + .25 * heavy_loss
                    parts['truck_bus_objectness'] = heavy_loss.detach()
                if capture_attention and not args.proposal_attention:
                    parts.update(gate_object_gain=object_gain, gate_background_gain=background_gain)
                    if training:
                        target_gain = torch.where(foreground, 1.25, .85)
                        error = F.smooth_l1_loss(score, target_gain.expand_as(score), reduction='none', beta=.2)
                        attention_loss = .5 * ((error * foreground).sum() / foreground.sum().clamp_min(1)
                                               + (error * background).sum() / background.sum().clamp_min(1))
                        loss = loss + args.attention_supervision * attention_loss
                        parts['attention_supervision'] = attention_loss.detach()
                if use_neighbors:
                    correction = (attention_scores.pop().float() - 1.) if args.proposal_attention else None
                    support, ranking, *attention_ranking = neighborhood_loss(
                        outputs, targets, neighbors, cfg, car_heading_scale=car_heading_scale,
                        attention=correction)
                    loss = loss + .25 * support + .5 * ranking
                    parts.update(neighbor=support.detach(), center_rank=ranking.detach())
                    if attention_ranking:
                        gate_rank, = attention_ranking
                        loss = loss + args.attention_supervision * gate_rank
                        parts.update(attention_rank=gate_rank.detach(),
                                     quality_correction_magnitude=correction.detach().clamp(-1, 1).abs().mean())
                if training and recovery_weights is not None:
                    if mined_weight_mass is None:
                        auxiliary = verified_heading_loss(outputs, targets, cfg)
                        loss = loss + .5 * auxiliary
                    else:
                        auxiliary = verified_heading_loss(
                            outputs, targets, cfg, objects_per_frame=max(.1, mined_weight_mass))
                        loss = loss + .2 * auxiliary
                    parts['verified_facing'] = auxiliary.detach()
                if camera_teacher:
                    distillation = camera_teacher_loss(outputs, boxes, tokens, camera_teacher, cfg, rotation)
                    loss = loss + .5 * distillation
                    parts['camera_teacher'] = distillation.detach()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite {phase} loss')
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            totals[2 + int(scaler.get_scale() < scale)] += 1
        else:
            if gt_headings is not None:
                gt_headings += gt_center_heading_counts(outputs, targets, cfg)
            cpu_outputs = tuple(t.cpu() for t in outputs)
            decoded = decode_near24(cpu_outputs, cfg, apply_heavy_calibration=False)
            if args.train_heavy:
                _, *other = assemble_outputs(cpu_outputs)
                cls = torch.zeros_like(cpu_outputs[0][:, :1])
                proposals = decode_detections((cls, *other), proposal_cfg, score_threshold=.05, apply_nms=False)
                if args.heavy_region_refinement or args.heavy_route_v2:
                    stage_boxes = (decoded, proposals, cpu_outputs[9], cpu_outputs[8][..., :10])
                    if args.heavy_center_refinement:
                        stage_boxes = (*stage_boxes, cpu_outputs[11])
                    predictions.extend((token, tuple(boxes.numpy() for boxes in stages))
                                       for token, *stages in zip(tokens, *stage_boxes))
                elif args.heavy_region_route:
                    predictions.extend((token, (pred.numpy(), raw.numpy(), route.numpy()))
                                       for token, pred, raw, route in zip(tokens, decoded, proposals, cpu_outputs[9]))
                else:
                    predictions.extend((token, (pred.numpy(), raw.numpy()))
                                       for token, pred, raw in zip(tokens, decoded, proposals))
            else:
                predictions.extend((token, boxes.numpy()) for token, boxes in zip(tokens, decoded))
        count = len(images)
        totals[0] += loss.detach().double() * count
        totals[1] += count
        for index, name in enumerate(component_names, 4):
            totals[index] += parts[name].double() * count
        if progress:
            now = monotonic()
            per_batch = (now - started) / batch_number
            phase_left = per_batch * (batches - batch_number)
            if training:
                epoch_time = per_batch * batches + val_estimate if val_estimate is not None else None
                remaining = phase_left + val_estimate if val_estimate is not None else None
            else:
                epoch_time = train_seconds + per_batch * batches
                remaining = phase_left
            if remaining is not None:
                remaining += (args.epochs - epoch) * epoch_time
            stats = {'loss': f'{float(loss.detach()):.3f}', 'run_ETA': duration(remaining)}
            if use_neighbors and (batch_number == 1 or batch_number % 50 == 0 or batch_number == batches):
                stats.update(neighbor=f'{float(parts["neighbor"]):.3f}', rank=f'{float(parts["center_rank"]):.3f}',
                             updates=int(totals[2]))
                if args.heavy_proposal_head:
                    stats.update(heavy_proposal=f'{float(parts["heavy_proposal"]):.3f}',
                                 heavy_subtype=f'{float(parts["heavy_subtype"]):.3f}')
                    if args.heavy_route_v2:
                        stats.update(dense_rank=f'{float(parts["heavy_dense_rank"]):.3f}',
                                     heavy_dims=f'{float(parts["heavy_dimensions"]):.3f}',
                                     gate=f'{float(parts["heavy_region_gate"]):.3f}',
                                     subtype=f'{float(parts["heavy_region_subtype"]):.3f}',
                                     route_rank=f'{float(parts["heavy_region_rank"]):.3f}',
                                     match_score=f'{float(parts["heavy_match_score"]):.3f}')
                        if args.heavy_center_refinement:
                            stats['heavy_xy'] = f'{float(parts["heavy_center_refinement"]):.3f}'
                    elif args.heavy_region_route:
                        stats['region_cls'] = f'{float(parts["heavy_region_classification"]):.3f}'
                    if args.heavy_region_refinement:
                        stats['region_quality'] = f'{float(parts["heavy_region_quality"]):.3f}'
                elif args.heavy_lidar_audit:
                    stats['truck_bus_obj'] = f'{float(parts["truck_bus_objectness"]):.3f}'
            if capture_attention and (batch_number == 1 or batch_number % 50 == 0 or batch_number == batches):
                if args.proposal_attention:
                    stats.update(attention_rank=f'{float(parts["attention_rank"]):.3f}',
                                 quality_delta=f'{float(parts["quality_correction_magnitude"]):.3f}')
                else:
                    stats.update(object_gain=f'{float(object_gain):.3f}', background_gain=f'{float(background_gain):.3f}')
            progress.update(count, stats)
            if not args.terminal_only and (batch_number == 1 or now - last_report >= 20):
                status = (f'Epoch {epoch}/{args.epochs} · {phase} · batch {batch_number}/{batches} · '
                          f'phase ETA {duration(phase_left)} · remaining training {duration(remaining)}')
                write_report(args.out, history, live=status)
                last_report = now
    if progress:
        progress.close()
    if capture_attention:
        gate_hook.remove()
    if training and args.heavy_proposal_head:
        heavy_hook.remove()
    if dist.is_initialized():
        dist.all_reduce(totals)
    loss_sum, frames, steps, skipped, *components = totals.cpu().tolist()
    averages = {name: value / max(frames, 1) for name, value in zip(component_names, components)}
    elapsed = monotonic() - started
    stats = dict(seconds=elapsed, frames_per_second=frames/max(elapsed, 1.e-6),
                loss=loss_sum / max(frames, 1), frames=int(frames), steps=int(steps),
                skipped_amp_steps=int(skipped), components=averages)
    if gt_headings is not None:
        if dist.is_initialized():
            dist.all_reduce(gt_headings)
        fields = ('labels', 'correct_polarity', 'axis_within_30', 'heading_within_30')
        stats['car_heading_at_gt_centers'] = {
            name: dict(zip(fields, counts))
            for name, counts in zip(('forward', 'backward'), gt_headings.cpu().tolist())
        }
    return stats, predictions


def transfer_kitti360_weights(model, state):
    """Transfer camera, spatial context, proposal and XY refinement tensors."""
    prefixes = (
        'image_encoder.', 'head.fine.', 'head.down2.', 'head.down4.', 'head.down8.',
        'head.lat8.', 'head.lat4.', 'head.lat2.', 'head.fuse4.', 'head.fuse2.', 'head.shared.',
        'head.heavy_proposals.context.', 'head.heavy_proposals.detail.',
        'head.heavy_proposals.predict.', 'head.heavy_region.center_refiner.',
    )
    if (state.get('partial_smoke_only', True) or tuple(state.get('classes', ())) != CLASSES
            or not state.get('schedule', {}).get('kitti360_heavy_repair')
            or any(state['config'].get(key) != getattr(model.cfg, key)
                   for key in ('backbone', 'image_width', 'image_height', 'feature_channels',
                               'bev_resolution', 'heights'))):
        raise ValueError('KITTI transfer requires a trained compatible RayBEV heavy-repair checkpoint')
    target = model.state_dict()
    source = state['model']
    selected = [key for key in target if key.startswith(prefixes)]
    if not all(any(key.startswith(prefix) for key in selected) for prefix in prefixes):
        raise ValueError('Target model is missing a required transfer module')
    for key in selected:
        if key not in source or source[key].shape != target[key].shape or not torch.isfinite(source[key]).all():
            raise ValueError(f'Incompatible KITTI-360 transfer tensor {key}')
        target[key] = source[key]
    model.load_state_dict(target, strict=True)
    return len(selected)


def train(args, rank, world, local, device):
    primary = rank == 0
    configure_tensor_sharing()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    cfg = Near24Config(backbone=args.backbone, bev_resolution=args.resolution).validate()
    extension = json.loads(args.train_extension.read_text()) if args.train_extension else None
    dataset_train, dataset_val, val_tokens = build_datasets(args, cfg, extension)
    cfg = fit_training_config(cfg, dataset_train.boxes)
    provenance = dict(
        source_calibration_sha256=sha256(args.source_calibration),
        canonical_calibration_sha256=sha256(args.canonical_calibration),
        train_annotations_sha256=sha256(dataset_train.annotation_path),
        val_annotations_sha256=sha256(dataset_val.annotation_path),
        canonical_warp="kitti360_native_letterbox_v1" if args.kitti360 else CANONICAL_WARP_VERSION,
    )
    partial = args.max_train_batches is not None or args.max_val_batches is not None
    center_views = (center_view_indices(args.center_view_manifest, dataset_train, provenance)
                    if args.center_view_manifest else None)
    heading_data = (load_heading_evidence(args.heading_evidence, dataset_train, provenance)
                    if args.heading_evidence else None)
    schedule = {key: getattr(args, key) for key in (
        'epochs', 'batch_size', 'lr', 'encoder_lr_mult', 'rotation_probability', 'feature_jitter_pixels',
        'camera_dropout', 'seed', 'amp', 'workers', 'max_train_batches', 'max_val_batches')}
    schedule.update(world_size=world)
    if args.kitti360_transfer:
        schedule['kitti360_transfer_sha256'] = sha256(args.kitti360_transfer)
    if args.kitti360:
        schedule["kitti360"] = True
    if args.kitti360_heavy_repair:
        schedule['kitti360_heavy_repair'] = True
    if args.facing_margin_weight:
        schedule['facing_margin_weight'] = args.facing_margin_weight
    if args.heavy_objectness_multiplier != 1.:
        schedule['heavy_objectness_multiplier'] = args.heavy_objectness_multiplier
    if args.diverse_heavy_sampling:
        schedule['diverse_heavy_sampling'] = True
    if args.center_view_manifest:
        schedule['center_view_manifest_sha256'] = sha256(args.center_view_manifest)
        schedule['center_view_probability'] = args.center_view_probability
    if args.center_neighborhood:
        schedule['center_neighborhood'] = True
    if args.lift_variant != 'fixed':
        schedule['lift_variant'] = args.lift_variant
    if args.bev_attention:
        schedule['bev_attention'] = True
    if args.proposal_attention:
        schedule['proposal_attention'] = True
    if args.heavy_proposal_head:
        schedule['heavy_proposal_head'] = True
    if args.heavy_region_route:
        schedule['heavy_region_route'] = True
    if args.heavy_region_refinement:
        schedule['heavy_region_refinement'] = True
    if args.heavy_route_v2:
        schedule['heavy_route_v2'] = True
        schedule['heavy_dense_subtype_weight'] = args.heavy_dense_subtype_weight
    if args.heavy_center_refinement:
        schedule['heavy_center_refinement'] = True
    if args.heavy_joint_readout:
        schedule['heavy_joint_readout'] = True
        if args.heavy_center_guard:
            schedule['heavy_center_guard'] = True
        if args.heavy_bus_proposal_quota:
            schedule['heavy_bus_proposal_quota'] = args.heavy_bus_proposal_quota
    if args.attention_lr_mult != 1. or args.attention_supervision:
        schedule.update(attention_lr_mult=args.attention_lr_mult, attention_supervision=args.attention_supervision)
    if heading_data:
        if args.heading_finetune:
            schedule['heading_finetune'] = True
        if args.late_bev:
            schedule['late_bev'] = True
        schedule.update(heading_evidence_sha256=sha256(args.heading_evidence),
                        verified_facing_weight=args.verified_facing_weight,
                        side_corruption_probability=args.side_corruption_probability)
    camera_teacher = (load_camera_teacher(args.camera_heading_teacher, dataset_train, provenance,
                                          schedule['heading_evidence_sha256'])
                      if args.camera_heading_teacher else None)
    if camera_teacher:
        schedule['camera_heading_teacher_sha256'] = sha256(args.camera_heading_teacher)
        print(f'Camera heading teacher supplies {sum(map(len, camera_teacher.values()))} TRAIN targets', flush=True)
    resumed = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    warm = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True) if args.init_checkpoint else None
    revision = None
    original_provenance = None
    extension_tokens = set()
    facing_by_token = None
    if args.annotation_revision:
        if extension:
            original_provenance, revision, extension_tokens = checked_extension(
                extension, dataset_train, provenance, args.annotation_revision)
            schedule['training_extension'] = {
                'sequence': extension['sequence'], 'frames': len(extension_tokens),
                'source_calibration_sha256': sha256(Path(extension['source_calibration'])),
                'canonical_calibration_sha256': sha256(Path(extension['canonical_calibration'])),
            }
        else:
            revision = checked_revision(args.annotation_revision, provenance)
        provenance['near24_revision_sha256'] = sha256(args.annotation_revision)
        if resumed is not None:
            cfg = replace(cfg, size_reference=tuple(resumed['config']['size_reference'])).validate()
        elif warm is not None:
            warm_provenance = provenance if args.center_parent else original_provenance or provenance
            cfg = revised_config(cfg, warm, warm_provenance, revision)
        facing_by_token = annotation_weights(dataset_train)
    if args.heavy_lidar_audit:
        supported_centers, evidence_sha = lidar_supported_centers(args.heavy_lidar_audit, revision)
        schedule['heavy_lidar_evidence_sha256'] = evidence_sha
    calibration_data = None
    if args.kitti360:
        facing_by_token = annotation_weights(dataset_train)
    if args.heavy_route_v2:
        if args.kitti360:
            split_info = json.loads((dataset_train.annotation_path.parent / 'split.json').read_text())
            dataset_train, calibration_data, calibration_split = split_heavy_calibration(
                dataset_train, sequence=split_info['calibration_drive'])
            cfg = fit_training_config(cfg, dataset_train.boxes)
            if args.kitti360_heavy_repair and (warm is not None or resumed is not None):
                previous = warm if warm is not None else resumed
                cfg = replace(cfg, size_reference=tuple(previous['config']['size_reference'])).validate()
        else:
            dataset_train, calibration_data, calibration_split = split_heavy_calibration(dataset_train)
        schedule['heavy_score_calibration_split'] = calibration_split
        schedule['heavy_route_objective'] = 'decoded_match_v2'
        if not args.kitti360:
            facing_by_token, heavy_facing_counts = heavy_motion_facing(
                dataset_train, args.heavy_lidar_audit.with_name('train_heavy_lidar.jsonl'),
                supported_centers, facing_by_token)
            if primary:
                print(f'Heavy heading motion-verified TRAIN boxes: {heavy_facing_counts}', flush=True)
    polarity_data = None
    polarity_baseline = None
    polarity_views = None
    revised_frames = len(facing_by_token) if facing_by_token is not None else 0
    fresh = args.fresh_heading_baseline is not None
    car_heading_scale = 1.
    facing_audit = None
    recovery_weights = None
    mined_weight_mass = None
    recovery = None
    crop_counts = None
    if args.heading_recovery_reference:
        recovery = json.loads(args.heading_recovery_reference.read_text())
        if recovery['provenance'] != (original_provenance or provenance):
            raise ValueError('Heading recovery requires the reference data split and calibration')
        seed_hash = sha256(args.init_checkpoint) if warm is not None else resumed['initialization']['sha256']
        if args.center_parent:
            if warm is not None:
                parent_schedule = warm['schedule']
                if (not parent_schedule.get('center_neighborhood') or parent_schedule.get('bev_attention')
                        or parent_schedule.get('front_rear_evidence_sha256')
                        or parent_schedule.get('heavy_lidar_evidence_sha256')
                        or parent_schedule.get('lift_variant', 'fixed') != 'fixed'
                        or warm['epoch'] != parent_schedule['epochs']
                        or parent_schedule.get('training_extension') != schedule['training_extension']):
                    raise ValueError('Require the completed fixed-lift center-neighborhood checkpoint')
                seed_hash = warm['initialization']['sha256']
            else:
                seed_hash = resumed['initialization']['recovery_seed_sha256']
        if seed_hash != recovery['checkpoint_sha256']:
            raise ValueError('Heading recovery must start from the pinned epoch-20 checkpoint')
        schedule['heading_recovery_reference_sha256'] = sha256(args.heading_recovery_reference)
    if fresh:
        polarity_baseline = json.loads(args.fresh_heading_baseline.read_text())
        if polarity_baseline['val_annotations_sha256'] != provenance['val_annotations_sha256']:
            raise ValueError('Fresh heading validation must use the pinned split')
        reference_sha = polarity_baseline['checkpoint_sha256']
        if args.front_rear_evidence:
            manifest, votes, capture = args.front_rear_evidence
            facing_by_token, car_heading_scale, facing_audit, crop_counts = corroborated_facing(
                dataset_train, facing_by_token or {}, manifest, votes, capture,
                original_provenance or provenance, reference_sha, extension_tokens)
            schedule['front_rear_evidence_sha256'] = [sha256(path) for path in args.front_rear_evidence]
        schedule['fresh_heading_baseline_sha256'] = sha256(args.fresh_heading_baseline)
        if args.fresh_heading_targets:
            verified = load_polarity_targets(args.fresh_heading_targets, dataset_train, provenance,
                                             reference_sha, normalize=False)
            if args.mined_heading_targets:
                recovery_weights, mined_weight_mass = load_mined_heading_weights(
                    args.mined_heading_targets, dataset_train, provenance, seed_hash, verified,
                    sha256(args.fresh_heading_targets), facing_by_token or {})
                schedule['mined_heading_targets_sha256'] = sha256(args.mined_heading_targets)
            else:
                balanced, scale, facing_audit = balanced_facing_weights(dataset_train, verified, facing_by_token or {})
            if recovery and not args.mined_heading_targets:
                recovery_weights = {}
                for row, boxes, ignored in zip(dataset_train.rows, dataset_train.boxes, dataset_train.ignore_boxes):
                    token = str(row['token'])
                    entries = verified.get(token, {})
                    priorities = [0.] * (len(boxes) + len(ignored))
                    for index, (_, direction) in entries.items():
                        # Favor verified forward examples for recovery. Assign
                        # the weight before any training-space rotation.
                        priorities[index] = balanced[token][index] * (1. if direction == 1 else .5)
                    recovery_weights[token] = priorities
                for group in facing_audit.values():
                    for direction, values in group.items():
                        factor = 1. if direction == 1 else .5
                        values['weight_mass'] = round(values['weight_mass'] * factor / scale, 2)
            elif not recovery:
                facing_by_token, car_heading_scale = balanced, scale
            schedule['fresh_heading_targets_sha256'] = sha256(args.fresh_heading_targets)
    if args.polarity_targets:
        reference_sha = sha256(args.polarity_reference)
        reference, ref_state = load_checkpoint(args.polarity_reference, args.canonical_calibration)
        if ref_state['provenance'] != provenance or ref_state['config'] != asdict(cfg):
            raise ValueError('Polarity reference must share the student data and model configuration')
        if warm and sha256(args.init_checkpoint) != reference_sha:
            raise ValueError('Start the first polarity epoch from the frozen reference weights')
        polarity_baseline = json.loads(args.polarity_baseline.read_text())
        if (polarity_baseline['checkpoint_sha256'] != reference_sha or
                polarity_baseline['val_annotations_sha256'] != provenance['val_annotations_sha256']):
            raise ValueError('Polarity baseline must be from the frozen reference on the pinned validation split')
        manifest = load_polarity_targets(args.polarity_targets, dataset_train, provenance, reference_sha)
        polarity_data = (reference.requires_grad_(False).to(device), manifest)
        if args.polarity_camera_cues:
            polarity_views = load_camera_polarity_views(args.polarity_targets, manifest)
            schedule['polarity_camera_cues'] = True
            if primary:
                print(f'Camera polarity training uses {sum(map(len, polarity_views.values()))} labeled crops', flush=True)
        schedule.update(polarity_reference_sha256=reference_sha,
                        polarity_targets_sha256=sha256(args.polarity_targets),
                        polarity_baseline_sha256=sha256(args.polarity_baseline))
    camera_front = args.camera_front_board_result is not None or args.center_parent
    architecture = CAMERA_FRONT_ARCHITECTURE if camera_front else ARCHITECTURE
    if args.camera_front_board_result:
        schedule['camera_front_board_probe'] = validate_camera_front_board_probe(
            args.camera_front_board_result, reference_sha)
        if args.camera_front_full_network:
            schedule['camera_front_full_network'] = True
    repartitioned = False
    if resumed is not None:
        if (resumed['architecture'] != architecture or resumed['config'] != asdict(cfg) or
                resumed['provenance'] != provenance or
                not resume_schedule_matches(resumed['schedule'], schedule, repartition=args.resume_repartition)):
            raise ValueError('Resume requires the same model, data, calibration, and training schedule')
        repartitioned = resumed['schedule'] != schedule
        initialization = resumed['initialization']
    elif warm is not None and args.kitti360_heavy_repair:
        if (warm.get('architecture') != architecture or tuple(warm.get('classes', ())) != CLASSES
                or warm.get('partial_smoke_only', True) or not warm.get('schedule', {}).get('kitti360')
                or any(warm['provenance'].get(field) != provenance[field] for field in
                       ('canonical_calibration_sha256', 'source_calibration_sha256', 'val_annotations_sha256'))
                or any(warm['config'].get(field) != value for field, value in asdict(cfg).items()
                       if field not in TRAIN_STATISTICS)):
            raise ValueError('KITTI-360 repair requires matching geometry, validation and detector configuration')
        initialization = dict(file=args.init_checkpoint.name, sha256=sha256(args.init_checkpoint),
                              checkpoint_epoch=warm['epoch'])
    elif warm is not None:
        model_config = asdict(cfg)
        differing_fields = {name for name, value in model_config.items() if warm['config'].get(name) != value}
        allowed_fields = TRAIN_STATISTICS if revision and (not recovery or extension) else set()
        expected_provenance = provenance if args.center_parent else original_provenance or provenance
        if (warm.get('architecture') != (architecture if recovery else ARCHITECTURE) or tuple(warm.get('classes', ())) != CLASSES
                or warm.get('partial_smoke_only', True) or differing_fields - allowed_fields
                or model_config.keys() != warm['config'].keys()
                or ((revision is None or recovery)
                    and warm['provenance'] != expected_provenance)):
            raise ValueError('Warm start requires trained weights with matching model, data, and calibration')
        initialization = dict(file=args.init_checkpoint.name, sha256=sha256(args.init_checkpoint),
                              checkpoint_epoch=warm['epoch'])
        if args.center_parent:
            initialization['recovery_seed_sha256'] = seed_hash
        if revision:
            initialization['source_train_annotations_sha256'] = revision['source_train_annotations_sha256']
        if args.facing_margin_weight and cfg.facing_loss != 'unit_vector':
            raise ValueError('Facing margin requires the continuous front-vector model')
    else:
        initialization = (dict(file=args.backbone_weights.name, sha256=sha256(args.backbone_weights))
                          if args.backbone_weights else dict(random_explicit=True))
    model = Near24Network(cfg, args.canonical_calibration, args.backbone_weights,
                          train_rotations=bool(args.rotation_probability), lift_variant=args.lift_variant,
                          bev_attention=args.bev_attention, proposal_attention=args.proposal_attention,
                          heavy_proposal_head=args.heavy_proposal_head,
                          heavy_region_route=args.heavy_region_route,
                          heavy_region_refinement=args.heavy_region_refinement,
                          heavy_route_v2=args.heavy_route_v2,
                          heavy_center_refinement=args.heavy_center_refinement,
                          heavy_joint_readout=args.heavy_joint_readout, native_camera_coverage=args.kitti360).to(device)
    if args.kitti360:
        for name, module in list(model.named_modules()):
            if isinstance(module, FixedStatsBatchNorm2d):
                normalizer = torch.nn.BatchNorm2d(module.num_features, eps=module.eps,
                                                  momentum=module.momentum).to(device)
                normalizer.load_state_dict(module.state_dict())
                parent, _, child = name.rpartition('.')
                setattr(model.get_submodule(parent), child, normalizer)
        if world > 1 and device.type == 'cuda':
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    if args.heavy_route_v2:
        model.heavy_dense_subtype_weight = args.heavy_dense_subtype_weight
        model.heavy_center_guard = args.heavy_center_guard
        model.heavy_bus_proposal_quota = args.heavy_bus_proposal_quota
    extension_lifts = None
    if extension:
        angles = (0, *ROTATION_ANGLES) if args.rotation_probability else (0,)
        extension_lifts = {angle: model.new_lift(extension['canonical_calibration'], angle).to(device)
                           for angle in angles}
    if camera_front and (resumed is not None or recovery):
        model.head.enable_camera_heading_probe(args.seed, zero_new=True)
    if resumed is not None:
        model.load_state_dict(resumed['model'], strict=True)
    elif warm is not None:
        if args.kitti360_heavy_repair:
            model.load_state_dict(warm['model'], strict=True)
        else:
            model.load_fixed_lift_weights(warm['model'])
        del warm
    if args.kitti360_transfer and resumed is None:
        source_state = torch.load(args.kitti360_transfer, map_location='cpu', weights_only=True)
        count = transfer_kitti360_weights(model, source_state)
        initialization['kitti360_transfer'] = dict(epoch=source_state['epoch'], tensors=count,
                                                  sha256=schedule['kitti360_transfer_sha256'])
        if primary:
            print(f'Transferred {count} tensors from KITTI-360 epoch {source_state["epoch"]}', flush=True)
        del source_state
    if heading_data:
        freeze_for_heading(model)
        if args.late_bev:
            model.head.shared.requires_grad_(True)
    if args.heading_finetune:
        encoder = model.image_encoder
        camera_layers = (encoder.adapter, encoder.network.C3_p3, encoder.network.reduce_conv1)
        bev_layers = (model.head.fuse4, model.head.fuse2, model.head.shared)
        for layer in (*camera_layers, *bev_layers):
            layer.requires_grad_(True)
    if camera_front:
        if resumed is None and not recovery:
            model.head.enable_camera_heading_probe(args.seed, zero_new=True)
        if not (args.camera_front_full_network or fresh):
            verify_camera_front_frozen(model, reference)
            branch_groups = freeze_for_camera_front(model)
    elif polarity_data:
        model.requires_grad_(False)
        encoder = model.image_encoder
        camera_layers = (encoder.adapter, encoder.network.C3_p3, encoder.network.reduce_conv1)
        bev_layers = (model.head.fuse4, model.head.fuse2, model.head.shared)
        for layer in (*camera_layers, *bev_layers, model.head.heading_features, model.head.predict['front']):
            layer.requires_grad_(True)
    wrapped = (DistributedDataParallel(model, device_ids=[local] if device.type == 'cuda' else None,
                                       broadcast_buffers=False) if world > 1 else model)
    groups = [
        dict(params=model.image_encoder.parameters(), lr=args.lr * args.encoder_lr_mult),
        dict(params=model.head.parameters(), lr=args.lr),
    ]
    if model.depth_gate is not None:
        groups.append(dict(params=model.depth_gate.parameters(), lr=args.lr))
    if heading_data:
        groups = [dict(params=[parameter for parameter in model.parameters() if parameter.requires_grad],
                       lr=args.lr)]
    if args.camera_front_full_network:
        front_modules = (model.head.camera_heading_projection, model.head.predict['front'])
        front_ids = {id(p) for layer in front_modules for p in layer.parameters()}
        groups = [
            dict(params=model.image_encoder.parameters(), lr=args.lr * args.encoder_lr_mult),
            dict(params=[p for p in model.head.parameters() if id(p) not in front_ids], lr=args.lr * .35),
            dict(params=[p for layer in front_modules for p in layer.parameters()], lr=args.lr),
        ]
    elif camera_front and not fresh:
        groups = branch_groups
    elif args.heading_finetune or polarity_data:
        groups = [
            dict(params=[p for layer in camera_layers for p in layer.parameters()],
                 lr=args.lr * args.encoder_lr_mult),
            dict(params=[p for layer in bev_layers for p in layer.parameters()], lr=args.lr * .5),
            dict(params=[p for layer in heading_modules(model) for p in layer.parameters() if p.requires_grad], lr=args.lr),
        ]
    polarity_camera = None
    camera_head = None
    if polarity_views:
        cue_channels = model.head.camera_heading_projection.out_channels if args.camera_front_full_network else cfg.feature_channels
        camera_head = torch.nn.Sequential(
            torch.nn.Linear(5 * cue_channels, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2)
        ).to(device)
        features = []

        def capture_camera(_module, _args, output):
            if torch.is_grad_enabled():
                features.append(output)

        model.image_encoder.register_forward_hook(capture_camera)
        distributed_head = (DistributedDataParallel(camera_head, device_ids=[local] if device.type == 'cuda' else None)
                            if world > 1 else camera_head)
        polarity_camera = distributed_head, features, polarity_views
        groups.append(dict(params=camera_head.parameters(), lr=args.lr))
        if resumed is not None:
            camera_head.load_state_dict(resumed['polarity_camera_head'], strict=True)
    if args.attention_lr_mult != 1.:
        gate_parameters = list(p for p in model.head.context_gate.parameters() if p.requires_grad)
        gate_ids = {id(p) for p in gate_parameters}
        for group in groups:
            group['params'] = [p for p in group['params'] if id(p) not in gate_ids]
        groups.append(dict(params=gate_parameters, lr=args.lr * args.attention_lr_mult))
    if args.heavy_proposal_head:
        heavy_parameters = list(model.head.heavy_proposals.parameters())
        if args.heavy_region_route:
            heavy_parameters.extend(model.head.heavy_region.parameters())
        heavy_ids = {id(p) for p in heavy_parameters}
        groups[1]['params'] = [p for p in groups[1]['params'] if id(p) not in heavy_ids]
        groups.append(dict(params=heavy_parameters, lr=args.lr * (1. if args.kitti360_heavy_repair else 4.)))
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .005)
    scaler = create_grad_scaler(args.amp and device.type == 'cuda')
    first, best, history = 1, (-1., -1.), []
    best_heavy = (-1., -1.)
    if resumed is not None:
        optimizer.load_state_dict(resumed['optimizer'])
        scheduler.load_state_dict(resumed['scheduler'])
        scaler.load_state_dict(resumed['scaler'])
        first, best, history = resumed['epoch'] + 1, tuple(resumed['best']), resumed['history']
        if args.heavy_route_v2:
            best_heavy = tuple(resumed.get('best_heavy', max(tuple(item['selection']) for item in history)))
        del resumed
    sampler_class = DiverseNear24Sampler if args.diverse_heavy_sampling else TrackBalancedSampler
    if args.heavy_lidar_audit:
        sampler = DiverseNear24Sampler(dataset_train, seed=args.seed, rank=rank, world_size=world,
                                       lidar_centers=supported_centers)
        if primary:
            print(f'LiDAR-supported TRAIN tracks for targeted sampling {sampler.track_counts}', flush=True)
    elif args.kitti360_heavy_repair:
        sampler = Kitti360HeavySampler(dataset_train, seed=args.seed, rank=rank, world_size=world,
                                      batch_size=args.batch_size)
        if primary:
            print(f'KITTI-360 heavy replay per epoch: {sampler.replay_counts} extra draws, '
                  f'positive frames {sampler.positive_frame_counts}, tracks {sampler.track_counts}', flush=True)
    elif args.kitti360:
        sampler = (DiverseNear24Sampler(dataset_train, seed=args.seed, rank=rank, world_size=world)
                   if args.heavy_proposal_head else DistributedSampler(
                       dataset_train, num_replicas=world, rank=rank, seed=args.seed))
    elif fresh:
        sampler = DistributedSampler(dataset_train, num_replicas=world, rank=rank, seed=args.seed)
    elif heading_data:
        sampler = HeadingViewSampler(dataset_train, heading_data[0], args.seed, rank, world)
    else:
        sampler = sampler_class(dataset_train, seed=args.seed, rank=rank, world_size=world)
    train_data = dataset_train
    if polarity_data:
        foreground, background = [], []
        for i, row in enumerate(dataset_train.rows):
            group = foreground if str(row['token']) in polarity_data[1] else background
            group.append(i)
        rng = np.random.default_rng(args.seed)
        context = rng.choice(background, min(len(background), len(foreground) // 2), replace=False)
        train_data = Subset(dataset_train, foreground + context.tolist())
        if repartitioned and len(train_data) % (world * args.batch_size):
            raise ValueError('Repartitioning requires complete global batches in the polarity training subset')
        sampler = DistributedSampler(train_data, num_replicas=world, rank=rank, seed=args.seed)
        if primary:
            print(f'Polarity retraining on {len(foreground)} visual-target frames and {len(context)} context frames',
                  flush=True)
    train_generator = torch.Generator()
    options = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_samples,
                   pin_memory=device.type == 'cuda', worker_init_fn=configure_tensor_sharing)
    if args.workers:
        options['prefetch_factor'] = 1
    train_loader = DataLoader(train_data, sampler=sampler, generator=train_generator,
                              drop_last=(args.center_parent or args.kitti360) and world > 1, **options)
    val_loader = DataLoader(dataset_val, sampler=ExactEvalSampler(dataset_val, rank, world), **options)
    if args.heavy_route_v2:
        calibration_loader = DataLoader(calibration_data,
                                        sampler=ExactEvalSampler(calibration_data, rank, world), **options)
    base = dict(architecture=architecture, classes=CLASSES, config=asdict(cfg),
                provenance=provenance, initialization=initialization, schedule=schedule,
                partial_smoke_only=partial)
    if primary and not args.resume:
        args.out.mkdir(parents=True)
        for label in ('source', 'canonical'):
            source = getattr(args, label + '_calibration')
            (args.out / f'{label}_calibration.json').write_bytes(source.read_bytes())
        (args.out / 'recipe.json').write_text(json.dumps(base, indent=2) + '\n')
        if facing_audit:
            (args.out / 'heading_weight_audit.json').write_text(json.dumps(facing_audit, indent=2) + '\n')
        boundary = footprint_boundary(dataset_val)
        (args.out / 'val_footprint_boundary.json').write_text(json.dumps(boundary, indent=2) + '\n')
    if primary:
        training_keys = {key for frame in track_keys(dataset_train) for key in frame if key is not None}
        validation_keys = track_keys(dataset_val)
        if repartitioned:
            print(f'Resuming at epoch {first} on {world} ranks with global batch {world * args.batch_size}', flush=True)
        print(f'{cfg.backbone}, {cfg.bev_height}x{cfg.bev_width}, ±24 m, ranks={world}, '
              f'batch/rank={args.batch_size}, TRAIN={len(dataset_train)}, VAL={len(dataset_val)}', flush=True)
        if revision:
            print(f'Verified TRAIN revision: {revised_frames} frames with facing weights', flush=True)
        if extension:
            print(f'TRAIN extension: {len(extension_tokens)} frames from {extension["sequence"]}', flush=True)
        if mined_weight_mass is not None:
            print(f'Mined heading evidence in {len(recovery_weights)} TRAIN frames with '
                  f'{mined_weight_mass:.3f} priority mass per frame', flush=True)
        if facing_audit:
            print(f'Balanced TRAIN car headings by range and view: {json.dumps(facing_audit)}', flush=True)
        if crop_counts:
            print(f'Camera-confirmed TRAIN car headings: {json.dumps(crop_counts)}', flush=True)
        if center_views:
            print(f'Center views: {sum(map(len, center_views.values()))} eligible boxes '
                  f'at probability {args.center_view_probability:.2f}', flush=True)
        if heading_data:
            print(f'Focused fine-tune with {len(heading_data[0])} corroborated TRAIN frames '
                  f'and {len(heading_data[1])} close side-view frames', flush=True)
    for epoch in range(first, args.epochs + 1):
        seed = args.seed + epoch * world + rank
        torch.manual_seed(seed)
        random.seed(seed)
        train_generator.manual_seed(seed)
        sampler.set_epoch(epoch - 1)
        train_stats, _ = epoch_batches(model, wrapped, train_loader, cfg, optimizer, scaler,
                                       device, args, True, epoch, primary, history,
                                       facing_by_token=facing_by_token, center_views=center_views,
                                       heading_data=heading_data, camera_teacher=camera_teacher, polarity_data=polarity_data,
                                       polarity_camera=polarity_camera, car_heading_scale=car_heading_scale,
                                       recovery_weights=recovery_weights, mined_weight_mass=mined_weight_mass,
                                       extension_lifts=extension_lifts, extension_tokens=extension_tokens)
        if train_stats['steps'] == 0:
            raise FloatingPointError('No optimizer updates this epoch')
        if args.heavy_route_v2:
            model.heavy_gate_floor = (0., 0.)
            local_calibration = heavy_calibration_records(model, calibration_loader, device, args.max_val_batches)
            if world > 1:
                shards = [None] * world
                dist.all_gather_object(shards, local_calibration)
                local_calibration = [record for shard in shards for record in shard]
            model.heavy_score_floor, score_calibration = calibrate_heavy_scores(local_calibration)
            if primary:
                print(f'  TRAIN post-NMS heavy score calibration: {score_calibration}', flush=True)
        val_stats, records = epoch_batches(model, wrapped, val_loader, cfg, optimizer, scaler,
                                           device, args, False, epoch, primary, history, train_stats["seconds"])
        if world > 1:
            gathered = [None] * world if primary else None
            dist.gather_object(records, gathered, dst=0)
        else:
            gathered = [records]
        scheduler.step()
        if not primary:
            continue
        merged = {token: boxes for shard in gathered for token, boxes in shard}
        if (len(merged) != sum(map(len, gathered)) or
                (args.max_val_batches is None and set(merged) != set(val_tokens))):
            raise RuntimeError('Duplicate or incomplete validation predictions')
        indices = [i for i, token in enumerate(val_tokens) if token in merged]
        predictions = [merged[val_tokens[i]] for i in indices]
        if args.heavy_center_refinement:
            predictions, proposals, routed_proposals, classified_proposals, original_proposals = zip(*predictions)
        elif args.heavy_region_refinement or args.heavy_route_v2:
            predictions, proposals, routed_proposals, classified_proposals = zip(*predictions)
        elif args.heavy_region_route:
            predictions, proposals, routed_proposals = zip(*predictions)
        elif args.train_heavy:
            predictions, proposals = zip(*predictions)
        truth = [dataset_val.boxes[i].numpy() for i in indices]
        report = evaluate_near24(
            predictions, truth, [validation_keys[i] for i in indices], training_keys,
            forward_heading_track=recovery.get('review_track') if recovery else None)
        if args.train_heavy:
            report['heavy_proposal_recall'] = heavy_proposal_recall(proposals, truth)
        if args.heavy_region_route:
            report['dedicated_heavy_route_recall'] = heavy_proposal_recall(routed_proposals, truth)
        if args.heavy_center_refinement:
            report['heavy_route_before_center_refinement'] = heavy_proposal_recall(original_proposals, truth)
        if args.heavy_region_refinement or args.heavy_route_v2:
            report['classified_heavy_route_recall'] = {
                name: heavy_proposal_recall([boxes[boxes[:, 7] == CLASSES.index(name)]
                                             for boxes in classified_proposals], truth)[name]
                for name in ('truck', 'bus')
            }
        if center_views or args.center_neighborhood:
            report['center_precision_sweep'] = center_precision_sweep(
                predictions, truth, max_threshold_percent=100 if args.heavy_route_v2 else 50)
        if heading_data:
            report['close_side_heading'] = heading_view_report(predictions, truth)
            if args.heading_finetune:
                oblique_unseen = [
                    (np.abs(np.cos(boxes[:, 6])) < math.cos(math.radians(30.))) &
                    np.asarray([key is not None and key not in training_keys
                                for key in validation_keys[i]], dtype=bool)
                    for i, boxes in zip(indices, truth)
                ]
                report['oblique_unseen_close_side_heading'] = heading_view_report(
                    predictions, truth, oblique_unseen)
        key = focused_selection(report) if heading_data else selection_key(report)
        if args.kitti360_heavy_repair:
            # General selection weights actual instances. A single rare
            # vehicle should not dominate promotion of the whole detector.
            center = report['center24']
            car_ap = center['detection']['class_results']['car'].get('AP_by_distance') or {}
            key = center['joint']['micro_joint_F1'] or 0., car_ap.get('2.0') or 0.
        heavy_key = key
        if args.heavy_route_v2:
            report['heavy_score_calibration'] = score_calibration
            calibrated = list(apply_heavy_score_floor(predictions, model.heavy_score_floor))
            calibrated_sweep = center_precision_sweep(calibrated, truth, max_threshold_percent=100)
            calibrated_counts = calibrated_sweep['splits']['center24']
            report['heavy_calibrated_val'] = {
                name: dict(matched=calibrated_counts[name]['matched'][0],
                           false_positives=calibrated_counts[name]['predicted'][0] -
                           calibrated_counts[name]['matched'][0],
                           gt_count=calibrated_counts[name]['gt_count'])
                for name in ('truck', 'bus')
            }
            if args.kitti360_heavy_repair:
                operating = exact_kitti360_heavy_report(
                    predictions, truth, [validation_keys[i] for i in indices])
                supported = [row for row in operating.values() if row['selection_supported']]
                heavy_recall = sum(row['matched'] / row['gt_count'] for row in supported) / max(1, len(supported))
                heavy_key = heavy_recall, *key
            else:
                operating = heavy_matched_fp_report(report['center_precision_sweep'], len(indices))
                heavy_recall = sum(row['matched'] / max(1, row['gt_count']) for row in operating.values()) / 2.
                key = heavy_key = heavy_recall, key[0]
            report['heavy_matched_fp'] = operating
            print(f'  Heavy validation at reference FP budgets: {operating}', flush=True)
        if fresh:
            report['car_heading_at_gt_centers'] = val_stats['car_heading_at_gt_centers']
        if polarity_data or fresh:
            report['close_side_heading'] = heading_view_report(predictions, truth)
            direction = report['center24']['car_longitudinal_heading']
            if polarity_data:
                key = (direction['backward']['polarity_accuracy'] or 0., key[0])
            report['polarity_acceptance'] = polarity_trial_gates(report, polarity_baseline)
            if args.camera_front_full_network or fresh:
                # The pinned baseline has zero backward headings within 30 degrees.
                recall = direction['backward']['heading_recall_within_30'] or 0.
                report['polarity_acceptance']['backward_heading_recall_within_30_at_least_3_percent'] = recall >= .03
        if recovery:
            report['polarity_acceptance'] = heading_recovery_gates(report, recovery)
        row = dict(epoch=epoch, train=train_stats, validation=val_stats, selection=key, metrics=report)
        history.append(row)
        if camera_front and not (args.camera_front_full_network or fresh):
            verify_camera_front_frozen(model, reference)
        state = dict(base, epoch=epoch, model=model.state_dict(), validation=report)
        if args.heavy_route_v2:
            state['heavy_gate_floor'] = model.heavy_gate_floor
            state['heavy_score_floor'] = model.heavy_score_floor
            state['heavy_dense_subtype_weight'] = model.heavy_dense_subtype_weight
        eligible = polarity_baseline is None or all(report['polarity_acceptance'].values())
        improved = eligible and key > best
        if improved:
            best = key
        heavy_improved = args.heavy_route_v2 and heavy_key > best_heavy
        if heavy_improved:
            best_heavy = heavy_key
            if not partial:
                save_checkpoint(args.out / 'best_heavy.pt', state)
        training_state = dict(state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                              scaler=scaler.state_dict(), best=best, history=history)
        if args.heavy_route_v2:
            training_state['best_heavy'] = best_heavy
        if camera_head is not None:
            training_state['polarity_camera_head'] = camera_head.state_dict()
        save_checkpoint(args.out / 'last.pt', training_state)
        if args.resume_repartition and epoch == first:
            recipe = args.out / 'recipe.json.tmp'
            recipe.write_text(json.dumps(base, indent=2) + '\n')
            recipe.replace(args.out / 'recipe.json')
        if improved and not partial:
            save_checkpoint(args.out / 'best_reliable.pt', state)
        if not args.terminal_only:
            temp = args.out / 'history.jsonl.tmp'
            temp.write_text(''.join(json.dumps(item, allow_nan=False) + '\n' for item in history))
            temp.replace(args.out / 'history.jsonl')
        recent = [item['train']['seconds'] + item['validation']['seconds']
                  for item in history[-3:] if 'seconds' in item['train']]
        remaining = (args.epochs - epoch) * sum(recent) / len(recent)
        status = (f'Epoch {epoch}/{args.epochs} · train {train_stats["frames_per_second"]:.1f} frames/s · '
                  f'train {duration(train_stats["seconds"])} · validation {duration(val_stats["seconds"])} · '
                  f'remaining training {duration(remaining)}')
        if not args.terminal_only:
            write_report(args.out, history, live=status if epoch < args.epochs else None)
        print(status, flush=True)
        if heading_data:
            cars = report['close_side_heading']['car']
            print(f'  Close-side cars | heading within 30° {cars["directed_hits"]}/{cars["gt_count"]} labels | '
                  f'front/back flips {cars["flip_count"]}/{cars["matched_count"]} matches', flush=True)
        if polarity_baseline is not None:
            print(f'  Polarity validation    {direction}', flush=True)
            print(f'  Polarity acceptance    {report["polarity_acceptance"]}', flush=True)
        detection = report['center24']['detection']
        ap = detection.get('tight_macro_AP_by_distance', {})
        joint = report['center24']['joint']['macro_joint_F1']
        if ap and joint is not None:
            print(f'  Validation within 24 m | AP @ 25 cm {ap["0.25"]:.1%} | '
                  f'AP @ 50 cm {ap["0.5"]:.1%} | detection + pose F1 {joint:.1%}', flush=True)
        if args.train_heavy:
            for name, row in report['heavy_proposal_recall'].items():
                class_result = detection.get('class_results', {}).get(name, {})
                ap50 = (class_result.get('AP_by_distance') or {}).get('0.5')
                ap_label = f'{ap50:.1%}' if ap50 is not None else 'n/a'
                print(f'  {name}: {row["hits"]["0.1"]}/{row["gt_count"]} objectness proposals '
                      f'within 50 cm at score .10 | AP @ 50 cm {ap_label}', flush=True)
                if args.heavy_region_route:
                    route = report['dedicated_heavy_route_recall'][name]
                    if args.heavy_center_refinement:
                        before = report['heavy_route_before_center_refinement'][name]['hits']['0.1']
                        print(f'  {name}: 50 cm proposal matches before/after center correction '
                              f'{before}/{route["hits"]["0.1"]}', flush=True)
                    print(f'  {name}: {route["hits"]["0.1"]}/{route["gt_count"]} dedicated top-{32 if args.heavy_route_v2 else 16} proposals '
                          'within 50 cm at score .10', flush=True)
                if args.heavy_region_refinement or args.heavy_route_v2:
                    correct = report['classified_heavy_route_recall'][name]['hits']['0.1']
                    matched = report['center24']['joint']['classes'][name]['matched_count']
                    print(f'  {name}: {correct} correct routed labels before suppression; '
                          f'{matched} final matches at score .10', flush=True)
        if args.center_neighborhood:
            trend = report['center24']['car_longitudinal_heading']
            car = report['center24']['joint']['classes']['car']
            heading = ' · '.join(
                f'{name} {row["correct_polarity"]}/{row["matches"]} correct' for name, row in trend.items())
            print(f'  Car localization P90 {car["center_p90_m"]} m · '
                  f'directed yaw mean {car["heading_mean_deg"]}° · {heading}', flush=True)
            fixed = {name: row['at_fixed_detection_recall']['0.5'] for name, row in trend.items()}
            heading_at_recall = ' · '.join(
                f'{name} {row["polarity_accuracy"]:.1%}' if row else f'{name} insufficient recall'
                for name, row in fixed.items())
            print(f'  Car polarity at 50% detection recall · {heading_at_recall}', flush=True)



def main():
    args = parse_args()
    rank, world, local, device = setup_distributed(args.allow_cpu)
    try:
        train(args, rank, world, local, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
