"""Label migration and diversified sampling for the fixed near24 network."""

from collections import Counter, defaultdict, deque
from dataclasses import replace
import json
import math

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import Sampler

from .config import CLASSES
from .near24_metrics import track_keys
from .sparse_training import TrackBalancedSampler
from .yolo26 import sha256


REVISION_VERSION = 'near24_lidar_facing_v1'
HEAVY_CLASSES = tuple(CLASSES.index(name) for name in ('truck', 'van', 'bus'))
TRUCK_BUS = tuple(CLASSES.index(name) for name in ('truck', 'bus'))
TRAIN_STATISTICS = {'training_class_counts', 'mean_training_objects', 'class_size_priors'}


def checked_revision(path, provenance):
    revision = json.loads(path.read_text())
    if revision.get('version') != REVISION_VERSION:
        raise ValueError('Unsupported near24 annotation revision')
    for key in ('source_calibration_sha256', 'val_annotations_sha256', 'train_annotations_sha256'):
        if revision.get(key) != provenance[key]:
            raise ValueError(f'Annotation revision does not match {key}')
    old_hash = revision.get('source_train_annotations_sha256', '')
    if (len(old_hash) != 64 or any(char not in '0123456789abcdef' for char in old_hash) or
            old_hash == provenance['train_annotations_sha256']):
        raise ValueError('Annotation revision requires distinct source and revised TRAIN hashes')
    return revision


def revised_config(cfg, checkpoint, provenance, revision):
    """Check the old data contract and retain the checkpoint's metric size decoding."""
    if checkpoint['provenance'] == provenance:
        return replace(cfg, size_reference=tuple(checkpoint['config']['size_reference'])).validate()
    expected = dict(provenance)
    expected.pop('near24_revision_sha256', None)
    expected['train_annotations_sha256'] = revision['source_train_annotations_sha256']
    if checkpoint['provenance'] != expected:
        raise ValueError('Annotation revision source must match the initialization checkpoint')
    return replace(cfg, size_reference=tuple(checkpoint['config']['size_reference'])).validate()


def annotation_weights(dataset):
    """Read per-box TRAIN annotations in the dataset's target order."""
    result = {}
    for row, indices, ignored in zip(dataset.rows, dataset.box_source_indices, dataset.ignore_boxes):
        if row['metainfo'].get('temporal_split') != 'train':
            raise ValueError('Facing weights must come from TRAIN annotations')
        ann = row['annos']
        if 'gt_facing_weight' not in ann:
            continue
        weights = np.asarray(ann['gt_facing_weight'], dtype=np.float32)
        if (weights.shape != (len(ann['gt_boxes']),) or not np.isfinite(weights).all() or
                ((weights < 0) | (weights > 1)).any()):
            raise ValueError(f"Invalid facing weights in frame {row['token']}")
        result[str(row['token'])] = np.r_[weights[indices], np.zeros(len(ignored), np.float32)].tolist()
    return result


def center_view_indices(path, dataset, provenance):
    """Resolve audited raw box indices to TRAIN target indices."""
    manifest = json.loads(path.read_text())
    if (manifest.get('version') != 'near24_center_views_v1' or
            any(manifest.get(key) != provenance[key] for key in
                ('train_annotations_sha256', 'source_calibration_sha256'))):
        raise ValueError('Center-view manifest differs from TRAIN annotations or calibration')
    pending = defaultdict(dict)
    for entry in manifest['boxes']:
        token, index = str(entry['token']), entry['index']
        if index in pending[token]:
            raise ValueError(f'Duplicate center-view box in {token}')
        pending[token][index] = entry
    result = {}
    for row, indices, boxes in zip(dataset.rows, dataset.box_source_indices, dataset.boxes):
        token = str(row['token'])
        entries = pending.pop(token, {})
        if not entries:
            continue
        if row['metainfo'].get('temporal_split') != 'train':
            raise ValueError('Center-view eligibility is TRAIN-only')
        for target_index, source_index in enumerate(indices):
            if source_index not in entries:
                continue
            entry = entries.pop(source_index)
            label = int(boxes[target_index, 7])
            if (label not in HEAVY_CLASSES or CLASSES[label] != entry['class_name'] or
                    str(row['metainfo']['sequence_id']) != entry['sequence'] or
                    str(row['annos']['gt_ids'][source_index]) != entry['track']):
                raise ValueError(f'Center-view box identity differs in {token}')
            result.setdefault(token, []).append(target_index)
        if entries:
            raise ValueError(f'Center-view box has no valid near24 target in {token}')
    if pending or not result:
        raise ValueError('Center-view manifest must identify existing TRAIN targets')
    return result


def viewpoint_bins(box):
    radius = math.hypot(box[0], box[1])
    angle = math.atan2(-box[1], -box[0]) - box[6]
    sector = int(math.floor((angle + math.pi / 8) / (math.pi / 4))) % 8
    band = int(np.searchsorted((8., 16., 20.), radius, side='right'))
    return band, sector


def lidar_supported_centers(report_path, revision):
    """Use the original TRAIN audit to identify LiDAR-supported truck/bus boxes."""
    report = json.loads(report_path.read_text())
    if (sha256(report_path) != revision['audit_sha256']
            or report['splits']['train']['annotations_sha256'] != revision['source_train_annotations_sha256']):
        raise ValueError('Heavy-vehicle evidence must match the audited TRAIN revision')
    evidence_path = report_path.with_name('train_heavy_lidar.jsonl')
    centers = set()
    with evidence_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            lidar = row.get('lidar')
            if (row['class_name'] in ('truck', 'bus') and lidar
                    and lidar['points_inside_above_road'] >= 10 and row['camera_max_delta_ms'] <= 20.):
                centers.add((str(row['token']), int(row['index']), str(row['sequence']),
                             str(row['track']), row['class_name']))
    return centers, sha256(evidence_path)


def heavy_center_objectness(objectness, targets, *, distributed_batch):
    """Average truck and bus center losses per represented class."""
    owners = targets[3][:, 0]
    masks = torch.stack([targets[2][:, 0] & (owners == cls) for cls in TRUCK_BUS])
    counts = masks.sum(dim=(1, 2, 3))
    errors = (F.softplus(-objectness[:, 0].float()) * masks).sum(dim=(1, 2, 3))
    world = 1
    if distributed_batch:
        dist.all_reduce(counts)
        world = dist.get_world_size()
    return world * (errors / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def heavy_proposal_loss(output, targets, *, distributed_batch):
    """Separate heavy foreground from background, with a balanced subtype loss."""
    output = output.float()
    centers = targets[2][:, 0]
    owners = targets[3][:, 0]
    truck, bus = (centers & (owners == cls) for cls in TRUCK_BUS)
    heavy = truck | bus
    other = centers & ~heavy
    background = targets[4][:, 0] & ~centers
    objectness = output[:, 0]
    subtype = output[:, 1:].log_softmax(dim=1)
    masks = torch.stack((truck, bus, other, background))
    counts = masks.sum(dim=(1, 2, 3))
    if distributed_batch:
        dist.all_reduce(counts)
    world = dist.get_world_size() if distributed_batch else 1
    pos, neg = F.softplus(-objectness), F.softplus(objectness)
    losses = torch.stack(((pos * truck).sum(), (pos * bus).sum(),
                          (neg * other).sum(), (neg * background).sum()))
    averages = world * losses / counts.clamp_min(1)
    class_losses = torch.stack((-(subtype[:, 0] * truck).sum(), -(subtype[:, 1] * bus).sum()))
    present = (counts[:2] > 0).sum().clamp_min(1)
    proposal = averages[:2].sum() / present + .5 * averages[2:].sum()
    classification = world * (class_losses / counts[:2].clamp_min(1)).sum() / present
    return proposal, classification


class DiverseNear24Sampler(TrackBalancedSampler):
    """Balance heavy views across drives and track aspect/range within each epoch."""

    def __init__(self, dataset, seed=3407, rank=0, world_size=1, lidar_centers=None):
        super().__init__(dataset, seed=seed, rank=rank, world_size=world_size)
        self.lidar_centers = lidar_centers
        groups = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
        coverage = defaultdict(set)
        for frame, (boxes, keys) in enumerate(zip(dataset.boxes, track_keys(dataset))):
            token = str(dataset.rows[frame]['token'])
            for box, key, raw in zip(boxes.tolist(), keys, dataset.box_source_indices[frame]):
                label = int(box[7])
                if label not in HEAVY_CLASSES or key is None:
                    continue
                if lidar_centers is not None and (token, int(raw), *key, CLASSES[label]) not in lidar_centers:
                    continue
                coverage[label].add(key)
                viewpoint = viewpoint_bins(box)
                frames = groups[label][key[0]][key][viewpoint]
                if not frames or frames[-1][0] != frame:
                    frames.append((frame, (key, viewpoint)))
        self.heavy_groups = {
            label: [[list(views.values()) for views in tracks.values()] for tracks in sequences.values()]
            for label, sequences in groups.items()
        }
        self.track_counts = {CLASSES[label]: len(keys) for label, keys in coverage.items()}
        if lidar_centers is not None and set(self.heavy_groups) != set(TRUCK_BUS):
            raise ValueError('Require LiDAR-supported TRAIN tracks for both trucks and buses')

    def _global_draws(self):
        if self.lidar_centers is None:
            yield from super()._global_draws()
            return
        rng = np.random.RandomState(self.seed + self.epoch)
        for _ in range(len(self) * self.world):
            label = int(rng.choice(TRUCK_BUS)) if rng.rand() < .25 else None
            yield int(rng.randint(len(self.dataset))), label

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch + 65536)
        selected = defaultdict(list)
        indices = []
        for index, label in self._global_draws():
            if label in self.heavy_groups:
                selected[label].append(len(indices))
            indices.append(index)

        def pick(items):
            return items[rng.randint(len(items))]

        for label, positions in selected.items():
            sequences = self.heavy_groups[label]
            placements = [item for tracks in sequences for views in tracks for frames in views for item in frames]
            unique_frames = len({frame for frame, _ in placements})
            unique_buckets = len({bucket for _, bucket in placements})
            frame_cap = max(4, math.ceil(1.2 * len(positions) / unique_frames))
            bucket_cap = max(8, math.ceil(1.4 * len(positions) / unique_buckets))
            frame_count = Counter()
            bucket_count = Counter()
            for position in positions:
                for _ in range(16):
                    frame, bucket = pick(pick(pick(pick(sequences))))
                    if frame_count[frame] < frame_cap and bucket_count[bucket] < bucket_cap:
                        break
                else:
                    available = [item for item in placements if frame_count[item[0]] < frame_cap]
                    preferred = [item for item in available if bucket_count[item[1]] < bucket_cap]
                    frame, bucket = pick(preferred or available)
                indices[position] = frame
                frame_count[frame] += 1
                bucket_count[bucket] += 1
        return iter(indices[self.rank::self.world])


class Kitti360HeavySampler(Sampler):
    """Visit every TRAIN frame, with limited replay of distinct heavy tracks."""

    max_extra_per_frame = 2
    class_fraction = .125

    def __init__(self, dataset, seed=3407, rank=0, world_size=1, batch_size=1):
        if not len(dataset) or world_size < 1 or not 0 <= rank < world_size or batch_size < 1:
            raise ValueError('Invalid KITTI-360 sampler data, rank or batch size')
        if any(row['metainfo'].get('temporal_split') != 'train' for row in dataset.rows):
            raise ValueError('KITTI-360 heavy replay is TRAIN-only')
        self.frame_count = len(dataset)
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.global_batch = world_size * batch_size
        groups = {label: defaultdict(set) for label in TRUCK_BUS}
        for frame, (boxes, keys) in enumerate(zip(dataset.boxes, track_keys(dataset))):
            for box, key in zip(boxes, keys):
                label = int(box[7])
                if label in groups and key is not None:
                    groups[label][key].add(frame)
        self.groups = {label: [sorted(frames) for frames in tracks.values()]
                       for label, tracks in groups.items()}
        self.track_counts = {CLASSES[label]: len(tracks) for label, tracks in self.groups.items()}
        self.positive_frame_counts = {
            CLASSES[label]: len({frame for track in tracks for frame in track})
            for label, tracks in self.groups.items()
        }
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        indices = list(range(self.frame_count))
        added = Counter()
        self.replay_counts = {}
        # Handle the rarer class first when both types share the same frames.
        for label in sorted(TRUCK_BUS, key=lambda label: self.positive_frame_counts[CLASSES[label]]):
            target = math.ceil(self.frame_count * self.class_fraction)
            queues = [deque(rng.permutation(track).tolist()) for track in self.groups[label]]
            selected = 0
            while queues and selected < target:
                active = []
                for index in rng.permutation(len(queues)):
                    queue = queues[index]
                    while queue and added[queue[0]] >= self.max_extra_per_frame:
                        queue.popleft()
                    if not queue:
                        continue
                    frame = queue.popleft()
                    added[frame] += 1
                    selected += 1
                    indices.append(frame)
                    if added[frame] < self.max_extra_per_frame:
                        queue.append(frame)
                    if queue:
                        active.append(queue)
                    if selected == target:
                        break
                queues = active
            self.replay_counts[CLASSES[label]] = selected
        # Complete the final global batch so drop_last never discards original frames.
        padding = (-len(indices)) % self.global_batch
        if padding:
            context = sorted(rng.permutation(self.frame_count).tolist(), key=added.__getitem__)
            indices.extend(np.resize(context, padding).tolist())
        rng.shuffle(indices)
        self.indices = indices[self.rank::self.world_size]

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return iter(self.indices)
