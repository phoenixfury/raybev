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
import random
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from raybev.canonical_warp import CANONICAL_WARP_VERSION
from raybev.config import CLASSES
from raybev.detection import make_targets
from raybev.near24 import (ARCHITECTURE, BACKBONES, ROTATION_ANGLES, Near24Config, Near24Network,
                           decode_near24, near24_loss)
from raybev.near24_heading_focus import (HeadingViewSampler, corrupt_side_views, focused_selection, freeze_for_heading,
                                         heading_train_mode, heading_view_report, load_heading_evidence)
from raybev.near24_lift import rotate_boxes
from raybev.near24_metrics import center_precision_sweep, evaluate_near24, footprint_boundary, selection_key, track_keys
from raybev.near24_training import (DiverseNear24Sampler, TRAIN_STATISTICS, annotation_weights,
                                    center_view_indices, checked_revision, revised_config)
from raybev.rosa_dataset import RosaCombinedDataset, collate_samples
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
    parser.add_argument('--backbone', choices=BACKBONES, default='yolox_tiny')
    parser.add_argument('--resolution', type=float, choices=(.20, .25), default=.20)
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument('--backbone-weights', type=Path)
    initialization.add_argument('--init-checkpoint', type=Path, help='Load trained model weights with a fresh optimizer')
    initialization.add_argument('--resume', type=Path, help='Resume from last.pt in the same run directory')
    initialization.add_argument('--random-init', action='store_true', help='Explicit ablation or CPU smoke')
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
    parser.add_argument('--center-view-manifest', type=Path)
    parser.add_argument('--center-view-probability', type=float, default=0.)
    parser.add_argument('--heading-evidence', type=Path)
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
    if (not math.isfinite(args.verified_facing_weight) or args.verified_facing_weight < 0. or
            not 0. <= args.side_corruption_probability <= 1.):
        parser.error('Invalid heading weight or side-view corruption probability')
    if (args.verified_facing_weight or args.side_corruption_probability) and not args.heading_evidence:
        parser.error('These heading options require a TRAIN evidence manifest')
    if args.heading_evidence and not (args.init_checkpoint or args.resume):
        parser.error('Heading-only training requires trained initialization or a matching resume')
    if args.annotation_revision and not (args.init_checkpoint or args.resume):
        parser.error('An annotation revision requires a trained initialization or resume')
    if args.resume is not None:
        if args.resume.resolve() != (args.out / 'last.pt').resolve():
            parser.error('--resume must point to last.pt under --out')
    elif args.out.exists():
        parser.error(f'Choose a new output directory: {args.out}')
    return args


def build_datasets(args, cfg):
    options = dict(root=args.root, calibration=args.source_calibration, canonical_calibration=args.canonical_calibration,
                   cfg=cfg, expected_size=(cfg.image_width, cfg.image_height), strict_size=False)
    train_ann = args.train_ann.resolve() if args.train_ann.is_file() else args.train_ann
    val_ann = args.val_ann.resolve() if args.val_ann.is_file() else args.val_ann
    train = RosaCombinedDataset(ann_file=train_ann, augment=True, **options)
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


def epoch_batches(model, wrapped, loader, cfg, optimizer, scaler, device, args, training, epoch, primary,
                  history, train_seconds=None, facing_by_token=None, center_views=None, heading_data=None):
    started = monotonic()
    model.train(training)
    if training and heading_data:
        heading_train_mode(model)
    limit = args.max_train_batches if training else args.max_val_batches
    component_names = ('objectness', 'center_classification', 'heavy_classification',
                       'regression', 'quality', 'heading_axis', 'heading_bin', 'facing_margin', 'verified_facing')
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
        facing = [facing_by_token.get(token) for token in tokens] if facing_by_token else []
        if all(weight is None for weight in facing):
            facing = None
        moves = None
        if center_views and args.center_view_probability:
            moves = [{index: center_rng.choice(axial) for index in center_views.get(token, ())
                      if center_rng.random() < args.center_view_probability} for token in tokens]
        targets = make_targets(boxes, cfg, device, return_class_ids=True, facing_weights=facing,
                               center_neighbors=moves, facing_priority=priority)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with cuda_autocast(training and args.amp and device.type == 'cuda'):
                outputs = (wrapped(images, rotation, args.feature_jitter_pixels, args.camera_dropout)
                           if training else model(images))
            loss, parts = near24_loss(outputs, targets, cfg, args.facing_margin_weight if training else 0.,
                                      args.heavy_objectness_multiplier if training else 1.,
                                      args.verified_facing_weight if training else 0.)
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
            decoded = decode_near24(tuple(t.cpu() for t in outputs), cfg)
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
            peak = (f'{torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB rank 0'
                    if device.type == 'cuda' else None)
            stats = {'loss': f'{float(loss.detach()):.3f}', 'run_ETA': duration(remaining)}
            if peak:
                stats['GPU_peak'] = peak
            progress.update(count, stats)
            if batch_number == 1 or now - last_report >= 20:
                status = (f'Epoch {epoch}/{args.epochs} · {phase} · batch {batch_number}/{batches} · '
                          f'phase ETA {duration(phase_left)} · remaining training {duration(remaining)}')
                if peak:
                    status += f' · GPU peak {peak}'
                write_report(args.out, history, live=status)
                last_report = now
    if progress:
        progress.close()
    if dist.is_initialized():
        dist.all_reduce(totals)
    loss_sum, frames, steps, skipped, *components = totals.cpu().tolist()
    averages = {name: value / max(frames, 1) for name, value in zip(component_names, components)}
    elapsed = monotonic() - started
    return dict(seconds=elapsed, frames_per_second=frames/max(elapsed, 1.e-6),
                rank0_peak_gpu_gib=(torch.cuda.max_memory_allocated(device)/2**30
                                    if primary and device.type == 'cuda' else None),
                loss=loss_sum / max(frames, 1), frames=int(frames), steps=int(steps),
                skipped_amp_steps=int(skipped), components=averages), predictions


def train(args, rank, world, local, device):
    primary = rank == 0
    configure_tensor_sharing()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    cfg = Near24Config(backbone=args.backbone, bev_resolution=args.resolution).validate()
    dataset_train, dataset_val, val_tokens = build_datasets(args, cfg)
    cfg = fit_training_config(cfg, dataset_train.boxes)
    provenance = dict(
        source_calibration_sha256=sha256(args.source_calibration),
        canonical_calibration_sha256=sha256(args.canonical_calibration),
        train_annotations_sha256=sha256(dataset_train.annotation_path),
        val_annotations_sha256=sha256(dataset_val.annotation_path),
        canonical_warp=CANONICAL_WARP_VERSION,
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
    if args.facing_margin_weight:
        schedule['facing_margin_weight'] = args.facing_margin_weight
    if args.heavy_objectness_multiplier != 1.:
        schedule['heavy_objectness_multiplier'] = args.heavy_objectness_multiplier
    if args.diverse_heavy_sampling:
        schedule['diverse_heavy_sampling'] = True
    if args.center_view_manifest:
        schedule['center_view_manifest_sha256'] = sha256(args.center_view_manifest)
        schedule['center_view_probability'] = args.center_view_probability
    if heading_data:
        schedule.update(heading_evidence_sha256=sha256(args.heading_evidence),
                        verified_facing_weight=args.verified_facing_weight,
                        side_corruption_probability=args.side_corruption_probability)
    resumed = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    warm = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True) if args.init_checkpoint else None
    revision = None
    facing_by_token = None
    if args.annotation_revision:
        revision = checked_revision(args.annotation_revision, provenance)
        provenance['near24_revision_sha256'] = sha256(args.annotation_revision)
        if resumed is not None:
            cfg = replace(cfg, size_reference=tuple(resumed['config']['size_reference'])).validate()
        else:
            cfg = revised_config(cfg, warm, provenance, revision)
        facing_by_token = annotation_weights(dataset_train)
    if resumed is not None:
        if (resumed['architecture'] != ARCHITECTURE or resumed['config'] != asdict(cfg) or
                resumed['provenance'] != provenance or resumed['schedule'] != schedule):
            raise ValueError('Resume requires the same model, data, calibration, and training schedule')
        initialization = resumed['initialization']
    elif warm is not None:
        model_config = asdict(cfg)
        differing_fields = {name for name, value in model_config.items() if warm['config'].get(name) != value}
        allowed_fields = TRAIN_STATISTICS if revision else set()
        if (warm.get('architecture') != ARCHITECTURE or tuple(warm.get('classes', ())) != CLASSES
                or warm.get('partial_smoke_only', True) or differing_fields - allowed_fields
                or model_config.keys() != warm['config'].keys()
                or (revision is None and warm['provenance'] != provenance)):
            raise ValueError('Warm start requires trained weights with matching model, data, and calibration')
        initialization = dict(file=args.init_checkpoint.name, sha256=sha256(args.init_checkpoint),
                              checkpoint_epoch=warm['epoch'])
        if revision:
            initialization['source_train_annotations_sha256'] = revision['source_train_annotations_sha256']
        if args.facing_margin_weight and cfg.facing_loss != 'unit_vector':
            raise ValueError('Facing margin requires the continuous front-vector model')
    else:
        initialization = (dict(file=args.backbone_weights.name, sha256=sha256(args.backbone_weights))
                          if args.backbone_weights else dict(random_explicit=True))
    model = Near24Network(cfg, args.canonical_calibration, args.backbone_weights,
                          train_rotations=bool(args.rotation_probability)).to(device)
    if resumed is not None:
        model.load_state_dict(resumed['model'], strict=True)
    elif warm is not None:
        model.load_state_dict(warm['model'], strict=True)
        del warm
    if heading_data:
        freeze_for_heading(model)
    wrapped = (DistributedDataParallel(model, device_ids=[local] if device.type == 'cuda' else None,
                                       broadcast_buffers=False) if world > 1 else model)
    groups = [
        dict(params=model.image_encoder.parameters(), lr=args.lr * args.encoder_lr_mult),
        dict(params=model.head.parameters(), lr=args.lr),
    ]
    if heading_data:
        groups = [dict(params=[parameter for parameter in model.parameters() if parameter.requires_grad],
                       lr=args.lr)]
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .005)
    scaler = create_grad_scaler(args.amp and device.type == 'cuda')
    first, best, history = 1, (-1., -1.), []
    if resumed is not None:
        optimizer.load_state_dict(resumed['optimizer'])
        scheduler.load_state_dict(resumed['scheduler'])
        scaler.load_state_dict(resumed['scaler'])
        first, best, history = resumed['epoch'] + 1, tuple(resumed['best']), resumed['history']
        del resumed
    sampler_class = DiverseNear24Sampler if args.diverse_heavy_sampling else TrackBalancedSampler
    if heading_data:
        sampler = HeadingViewSampler(dataset_train, heading_data[0], args.seed, rank, world)
    else:
        sampler = sampler_class(dataset_train, seed=args.seed, rank=rank, world_size=world)
    train_generator = torch.Generator()
    options = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_samples,
                   pin_memory=device.type == 'cuda', worker_init_fn=configure_tensor_sharing)
    if args.workers:
        options['prefetch_factor'] = 1
    train_loader = DataLoader(dataset_train, sampler=sampler, generator=train_generator, **options)
    val_loader = DataLoader(dataset_val, sampler=ExactEvalSampler(dataset_val, rank, world), **options)
    base = dict(architecture=ARCHITECTURE, classes=CLASSES, config=asdict(cfg),
                provenance=provenance, initialization=initialization, schedule=schedule,
                partial_smoke_only=partial)
    if primary and not args.resume:
        args.out.mkdir(parents=True)
        for label in ('source', 'canonical'):
            source = getattr(args, label + '_calibration')
            (args.out / f'{label}_calibration.json').write_bytes(source.read_bytes())
        (args.out / 'recipe.json').write_text(json.dumps(base, indent=2) + '\n')
        boundary = footprint_boundary(dataset_val)
        (args.out / 'val_footprint_boundary.json').write_text(json.dumps(boundary, indent=2) + '\n')
    if primary:
        training_keys = {key for frame in track_keys(dataset_train) for key in frame if key is not None}
        validation_keys = track_keys(dataset_val)
        print(f'{cfg.backbone}, {cfg.bev_height}x{cfg.bev_width}, ±24 m, ranks={world}, '
              f'batch/rank={args.batch_size}, TRAIN={len(dataset_train)}, VAL={len(dataset_val)}', flush=True)
        if revision:
            print(f'Verified TRAIN revision: {len(facing_by_token)} frames with facing weights', flush=True)
        if center_views:
            print(f'Center views: {sum(map(len, center_views.values()))} eligible boxes '
                  f'at probability {args.center_view_probability:.2f}', flush=True)
        if heading_data:
            print(f'Heading-only fine-tune with {len(heading_data[0])} corroborated TRAIN frames '
                  f'and {len(heading_data[1])} close side-view frames', flush=True)
    for epoch in range(first, args.epochs + 1):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        seed = args.seed + epoch * world + rank
        torch.manual_seed(seed)
        random.seed(seed)
        train_generator.manual_seed(seed)
        sampler.set_epoch(epoch - 1)
        train_stats, _ = epoch_batches(model, wrapped, train_loader, cfg, optimizer, scaler,
                                       device, args, True, epoch, primary, history,
                                       facing_by_token=facing_by_token, center_views=center_views,
                                       heading_data=heading_data)
        if train_stats['steps'] == 0:
            raise FloatingPointError('No optimizer updates this epoch')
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
        truth = [dataset_val.boxes[i].numpy() for i in indices]
        report = evaluate_near24(predictions, truth, [validation_keys[i] for i in indices], training_keys)
        if center_views:
            report['center_precision_sweep'] = center_precision_sweep(predictions, truth)
        if heading_data:
            report['close_side_heading'] = heading_view_report(predictions, truth)
        key = focused_selection(report) if heading_data else selection_key(report)
        row = dict(epoch=epoch, train=train_stats, validation=val_stats, selection=key, metrics=report)
        history.append(row)
        state = dict(base, epoch=epoch, model=model.state_dict(), validation=report)
        improved = key > best
        if improved:
            best = key
        save_checkpoint(args.out / 'last.pt', dict(state, optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), best=best, history=history))
        if improved and not partial:
            save_checkpoint(args.out / 'best_reliable.pt', state)
        temp = args.out / 'history.jsonl.tmp'
        temp.write_text(''.join(json.dumps(item, allow_nan=False) + '\n' for item in history))
        temp.replace(args.out / 'history.jsonl')
        recent = [item['train']['seconds'] + item['validation']['seconds']
                  for item in history[-3:] if 'seconds' in item['train']]
        remaining = (args.epochs - epoch) * sum(recent) / len(recent)
        status = (f'Epoch {epoch}/{args.epochs} · train {train_stats["frames_per_second"]:.1f} frames/s · '
                  f'train {duration(train_stats["seconds"])} · validation {duration(val_stats["seconds"])} · '
                  f'remaining training {duration(remaining)}')
        write_report(args.out, history, live=status if epoch < args.epochs else None)
        print(status, flush=True)
        if heading_data:
            cars = report['close_side_heading']['car']
            print(f'  Close-side cars | heading within 30° {cars["directed_hits"]}/{cars["gt_count"]} labels | '
                  f'front/back flips {cars["flip_count"]}/{cars["matched_count"]} matches', flush=True)
        detection = report['center24']['detection']
        ap = detection.get('tight_macro_AP_by_distance', {})
        joint = report['center24']['joint']['macro_joint_F1']
        if ap and joint is not None:
            print(f'  Validation within 24 m | AP @ 25 cm {ap["0.25"]:.1%} | '
                  f'AP @ 50 cm {ap["0.5"]:.1%} | detection + pose F1 {joint:.1%}', flush=True)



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
