#!/usr/bin/env python3
"""Fine-tune RayBEV on native data with KITTI-360 auxiliary batches."""
import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raybev.detection import make_targets
from raybev.geometry import load_cameras
from raybev.near24 import canonical_bgr, decode_near24, load_checkpoint, near24_loss
from raybev.near24_centers import neighborhood_loss, neighborhood_targets
from raybev.near24_heavy_protocol import calibrate_heavy_scores, split_heavy_calibration
from raybev.near24_heavy_route_v2_training import (
    center_refinement_loss, heavy_route_v2_dense_loss, heavy_route_v2_region_loss,
)
from raybev.near24_metrics import evaluate_near24, selection_key, track_keys
from raybev.near24_training import Kitti360HeavySampler, annotation_weights
from raybev.rosa_dataset import RosaCombinedDataset, collate_samples
from raybev.training import fit_training_config
from raybev.yolo26 import sha256
from train_combined_rosa_ddp import ExactEvalSampler, create_grad_scaler, cuda_autocast, save_checkpoint
from train_near24 import configure_tensor_sharing, setup_distributed


class MixedRayBEV(nn.Module):
    def __init__(self, native, kitti, kitti_calibration, alternate, alternate_tokens):
        super().__init__()
        self.native = native
        self.alternate = native.new_lift(alternate) if alternate else None
        self.alternate_tokens = alternate_tokens
        self.kitti_cfg = fit_training_config(native.cfg, kitti.boxes) if kitti is not None else None
        if kitti is not None:
            self.kitti_lift = native.new_lift(kitti_calibration)
            self.kitti_readout = nn.ModuleDict({name: copy.deepcopy(getattr(native.head, name))
                for name in ('classification', 'geometry', 'heading_features', 'predict')})
            # KITTI teaches axis and geometry. Its camera slots have different
            # directions, so the native signed-heading inputs are private.
            self.kitti_readout['predict']['front'] = nn.Conv2d(32, 2, 1)
            self.kitti_readout['predict']['front'].requires_grad_(False)

    def native_forward(self, images, tokens, boxes=None):
        indices = tuple(index for index, token in enumerate(tokens) if token in self.alternate_tokens)
        return self.native(images, alternate_lift=self.alternate if indices else None,
                           alternate_indices=indices, region_targets=boxes)

    def forward(self, images, boxes, tokens, facing, kitti=False):
        if kitti:
            cfg = self.kitti_cfg
            batch, views, _, height, width = images.shape
            features = self.native.image_encoder(
                canonical_bgr(images).reshape(batch * views, 3, height, width))
            with torch.autocast(device_type=images.device.type, enabled=False):
                bev = self.kitti_lift(features.reshape(batch, views, *features.shape[1:]).float(),
                                     depth_gate=self.native.depth_gate)
            _, shared = self.native.head.shared_features(bev)
            head = self.kitti_readout
            cls = head['classification'](shared)
            geometry = head['geometry'](shared)
            axis = head['heading_features'](shared)
            outputs = tuple(head['predict'][key](features) for key, features in zip(
                ('cls', 'off', 'z', 'dim', 'axis', 'qual', 'front', 'obj'),
                (cls, geometry, geometry, geometry, axis, geometry, axis.detach(), cls)))
            targets = make_targets(boxes, cfg, images.device, return_class_ids=True,
                                   facing_weights=[[0.] * len(frame) for frame in boxes])
            visible = self.kitti_lift.weights.sum((0, 1)) > 0
            targets = (*targets[:4], targets[4] & visible, *targets[5:])
            loss, _ = near24_loss(outputs, targets, cfg, distributed_batch=dist.is_initialized())
            return loss

        cfg = self.native.cfg
        dense = []
        handle = self.native.head.heavy_proposals.register_forward_hook(
            lambda _module, _inputs, result: dense.append(result))
        try:
            *outputs, region = self.native_forward(images, tokens, boxes)
        finally:
            handle.remove()
        targets = make_targets(boxes, cfg, images.device, return_class_ids=True, facing_weights=facing)
        targets, neighbors = neighborhood_targets(targets)
        loss, _ = near24_loss(outputs, targets, cfg, distributed_batch=dist.is_initialized())
        support, ranking = neighborhood_loss(outputs, targets, neighbors, cfg)
        proposal, subtype, rank, dimensions = heavy_route_v2_dense_loss(
            dense[0], outputs, targets, neighbors, cfg, distributed_batch=dist.is_initialized())
        gate, region_subtype, region_rank, quality, match = heavy_route_v2_region_loss(
            *region[:2], distributed_batch=dist.is_initialized())
        center = center_refinement_loss(*region[2:], distributed_batch=dist.is_initialized())
        return (loss + .25 * (support + subtype + region_subtype) +
                .5 * (ranking + proposal + rank + dimensions + gate + region_rank + quality + match) + center)


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('native-root', 'native-val', 'native-source', 'native-canonical', 'seed-checkpoint', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('native-train', 'native-alt-source', 'native-alt-canonical', 'kitti-root', 'kitti-prepared'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--native-alt-sequence', action='append', default=[])
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--kitti-weight', type=float, default=.25)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--max-batches', type=int)
    parser.add_argument('--allow-cpu', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.kitti_weight < 0 or args.kitti_weight > 1:
        parser.error('KITTI weight must be between 0 and 1')
    if args.kitti_weight and not (args.kitti_root and args.kitti_prepared):
        parser.error('Pass the KITTI root and the prepared TRAIN directory')
    if len([value for value in (args.native_alt_sequence, args.native_alt_source,
                               args.native_alt_canonical) if value]) not in (0, 3):
        parser.error('Alternate rig requires both calibrations and sequence names')
    if not args.allow_cpu and (args.epochs < 6 or args.batch_size < 8):
        parser.error('Require at least six epochs and eight samples per GPU')
    return args


@torch.no_grad()
def evaluate(model, loader, device, limit, *, calibrate=False):
    model.eval()
    records = []
    for step, (images, boxes, tokens) in enumerate(loader, 1):
        outputs = model.native_forward(images.to(device, non_blocking=True), tokens)
        results = decode_near24(tuple(item.cpu() for item in outputs), model.native.cfg,
                                apply_heavy_calibration=not calibrate)
        records.extend((str(token), pred.numpy(), truth.numpy())
                       for token, pred, truth in zip(tokens, results, boxes))
        if step == limit:
            break
    if dist.is_initialized():
        shards = [None] * dist.get_world_size()
        dist.all_gather_object(shards, records)
        records = [record for shard in shards for record in shard]
    return records


def train(args, rank, world, local, device):
    configure_tensor_sharing()
    torch.manual_seed(args.seed)
    native, seed = load_checkpoint(args.seed_checkpoint, args.native_canonical, allow_smoke=args.allow_cpu)
    if not native.heavy_joint_readout or seed['schedule'].get('kitti360'):
        raise ValueError('Use the native RayBEV joint-readout checkpoint')
    if sha256(args.native_source) != seed['provenance']['source_calibration_sha256']:
        raise ValueError('Native source calibration differs from seed checkpoint')
    if sha256(args.native_val) != seed['provenance']['val_annotations_sha256']:
        raise ValueError('Use the original pinned native validation PKL')

    cfg = native.cfg
    options = dict(cfg=cfg, strict_size=False, expected_size=(cfg.image_width, cfg.image_height))
    native_options = dict(root=args.native_root, calibration=args.native_source,
                          canonical_calibration=args.native_canonical, **options)
    alternates = {name: (args.native_alt_source, args.native_alt_canonical)
                  for name in args.native_alt_sequence}
    train_path = (args.native_train or args.native_root / 'annotations/fisheye3dod_infos_train.pkl').resolve()
    native_train = RosaCombinedDataset(ann_file=train_path, augment=True,
                                       sequence_calibration=alternates, **native_options)
    native_val = RosaCombinedDataset(ann_file=args.native_val.resolve(), **native_options)
    train_tokens = {str(row['token']) for row in native_train.rows}
    val_tokens = {str(row['token']) for row in native_val.rows}
    if (train_tokens & val_tokens or len(train_tokens) != len(native_train) or
            len(val_tokens) != len(native_val) or
            any(row['metainfo'].get('temporal_split') != 'val' for row in native_val.rows)):
        raise ValueError('Native TRAIN and pinned VAL must have unique disjoint tokens')
    alternate_tokens = {str(row['token']) for row in native_train.rows
                        if row['metainfo']['sequence_id'] in alternates}
    if alternates and {row['metainfo']['sequence_id'] for row in native_train.rows
                       if str(row['token']) in alternate_tokens} != set(alternates):
        raise ValueError('Alternate rig sequence is absent from native TRAIN')
    verified = annotation_weights(native_train)
    native_train, calibration, split_info = split_heavy_calibration(native_train)
    kitti = kitti_calibration = None
    if args.kitti_weight:
        kitti_calibration = args.kitti_prepared / 'calibration.json'
        kitti = RosaCombinedDataset(
            args.kitti_root, (args.kitti_prepared / 'train.pkl').resolve(),
            box_frame='BASELINK', augment=True,
            native_image_sizes={cam.name: (cam.width, cam.height) for cam in load_cameras(kitti_calibration)},
            **options)
    model = MixedRayBEV(native, kitti, kitti_calibration, args.native_alt_canonical, alternate_tokens).to(device)
    wrapped = (nn.parallel.DistributedDataParallel(
        model, device_ids=[local] if device.type == 'cuda' else None,
        find_unused_parameters=True, broadcast_buffers=False)
        if dist.is_initialized() else model)
    params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW([
        dict(params=[param for name, param in params if name.startswith('native.image_encoder.')],
             lr=args.lr * .1),
        dict(params=[param for name, param in params if not name.startswith('native.image_encoder.')],
             lr=args.lr),
    ], weight_decay=.01)
    use_amp = device.type == 'cuda'
    scaler = create_grad_scaler(use_amp)
    native_sampler = DistributedSampler(native_train, num_replicas=world, rank=rank, seed=args.seed)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_samples,
                          pin_memory=use_amp, worker_init_fn=configure_tensor_sharing)
    train_loader = DataLoader(native_train, sampler=native_sampler, drop_last=True, **loader_options)
    if not len(train_loader):
        raise ValueError('No complete native batch per rank')
    val_loader = DataLoader(native_val, sampler=ExactEvalSampler(native_val, rank, world), **loader_options)
    cal_loader = DataLoader(calibration, sampler=ExactEvalSampler(calibration, rank, world), **loader_options)
    if kitti is not None:
        kitti_sampler = Kitti360HeavySampler(kitti, seed=args.seed, rank=rank, world_size=world,
                                            batch_size=args.batch_size)
        kitti_loader = DataLoader(kitti, sampler=kitti_sampler, drop_last=True, **loader_options)
    else:
        kitti_loader = None
    best = None
    history = []
    if rank == 0:
        args.out.mkdir(parents=True)
        for kind, path in (('source', args.native_source), ('canonical', args.native_canonical)):
            (args.out / f'{kind}_calibration.json').write_bytes(path.read_bytes())
        print(f'RayBEV native TRAIN {len(native_train)}, pinned VAL {len(native_val)}, '
              f'KITTI TRAIN {len(kitti) if kitti is not None else 0}, batch/GPU {args.batch_size}', flush=True)

    def update(batch, auxiliary):
        images, boxes, tokens = batch
        facing = [verified.get(str(token), [0.] * len(frame)) for token, frame in zip(tokens, boxes)]
        optimizer.zero_grad(set_to_none=True)
        with cuda_autocast(use_amp):
            loss = wrapped(images.to(device, non_blocking=True), boxes, tokens, facing, kitti=auxiliary)
            if auxiliary:
                loss = loss * args.kitti_weight
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite RayBEV training loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        scaler.step(optimizer)
        scaler.update()
        return float(loss.detach())

    for epoch in range(1, args.epochs + 1):
        model.train()
        native_sampler.set_epoch(epoch)
        if kitti_loader is not None:
            kitti_sampler.set_epoch(epoch)
            auxiliary_batches = iter(kitti_loader)
        kitti_loss = None
        for step, batch in enumerate(train_loader, 1):
            native_loss = update(batch, False)
            if kitti_loader is not None and step % 3 == 0:
                try:
                    auxiliary_batch = next(auxiliary_batches)
                except StopIteration:
                    auxiliary_batches = iter(kitti_loader)
                    auxiliary_batch = next(auxiliary_batches)
                kitti_loss = update(auxiliary_batch, True)
            if rank == 0 and (step == 1 or step % 20 == 0 or step == args.max_batches):
                print(f'Epoch {epoch}/{args.epochs} batch {step}/{len(train_loader)} '
                      f'native loss={native_loss:.4f}, weighted KITTI loss={kitti_loss}', flush=True)
            if step == args.max_batches:
                break
        cal_records = evaluate(model, cal_loader, device, args.max_batches, calibrate=True)
        native.heavy_score_floor, calibration_report = calibrate_heavy_scores(
            [(pred, truth) for _, pred, truth in cal_records])
        records = evaluate(model, val_loader, device, args.max_batches)
        if rank == 0:
            by_token = {token: (pred, truth) for token, pred, truth in records}
            if len(by_token) != len(records) or (not args.max_batches and set(by_token) != val_tokens):
                raise ValueError('Incomplete or duplicate native validation predictions')
            keyed = [(by_token[str(row['token'])], key)
                     for row, key in zip(native_val.rows, track_keys(native_val)) if str(row['token']) in by_token]
            report = evaluate_near24([pair[0][0] for pair in keyed], [pair[0][1] for pair in keyed],
                                     [pair[1] for pair in keyed])
            key = selection_key(report)
            history.append(dict(epoch=epoch, selection=key, validation=report, calibration=calibration_report))
            metrics = report['center24']
            for name in ('car', 'truck', 'bus'):
                detection = metrics['detection']['class_results'][name]
                joint = metrics['joint']['classes'][name]
                print(f'Epoch {epoch} native VAL {name} '
                      f'AP@0.5m={(detection.get("AP_by_distance") or {}).get("0.5")} '
                      f'center mean m={joint["center_mean_m"]} '
                      f'heading mean deg={joint["heading_mean_deg"]}', flush=True)
            print(f'Epoch {epoch} selection={key}, heavy thresholds={native.heavy_score_floor}', flush=True)
            state = {**seed, 'model': native.state_dict(), 'epoch': epoch, 'history': history,
                     'heavy_score_floor': native.heavy_score_floor, 'partial_smoke_only': bool(args.max_batches),
                     'provenance': {**seed['provenance'], 'train_annotations_sha256': sha256(train_path)},
                     'schedule': {**seed['schedule'], 'epochs': args.epochs, 'mixed_kitti_weight': args.kitti_weight,
                                  'mixed_kitti_train_sha256': sha256(args.kitti_prepared / 'train.pkl') if kitti else None,
                                  'heavy_score_calibration_split': split_info}}
            for name in ('optimizer', 'scaler', 'scheduler'):
                state.pop(name, None)
            save_checkpoint(args.out / 'last.pt', state)
            if best is None or key > best:
                best = key
                save_checkpoint(args.out / 'best.pt', state)


if __name__ == '__main__':
    arguments = read_args()
    rank, world, local, device = setup_distributed(arguments.allow_cpu)
    try:
        train(arguments, rank, world, local, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
