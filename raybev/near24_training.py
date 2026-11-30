"""Label migration and diversified sampling for the fixed near24 network."""

from collections import Counter, defaultdict
from dataclasses import replace
import json
import math

import numpy as np

from .config import CLASSES
from .near24_metrics import track_keys
from .sparse_training import TrackBalancedSampler
from .yolo26 import sha256


REVISION_VERSION = 'near24_lidar_facing_v1'
HEAVY_CLASSES = tuple(CLASSES.index(name) for name in ('truck', 'van', 'bus'))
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


class DiverseNear24Sampler(TrackBalancedSampler):
    """Balance heavy views across drives and track aspect/range within each epoch."""

    def __init__(self, dataset, seed=3407, rank=0, world_size=1):
        super().__init__(dataset, seed=seed, rank=rank, world_size=world_size)
        groups = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
        for frame, (boxes, keys) in enumerate(zip(dataset.boxes, track_keys(dataset))):
            for box, key in zip(boxes.tolist(), keys):
                label = int(box[7])
                if label not in HEAVY_CLASSES or key is None:
                    continue
                viewpoint = viewpoint_bins(box)
                frames = groups[label][key[0]][key][viewpoint]
                if not frames or frames[-1][0] != frame:
                    frames.append((frame, (key, viewpoint)))
        self.heavy_groups = {
            label: [[list(views.values()) for views in tracks.values()] for tracks in sequences.values()]
            for label, sequences in groups.items()
        }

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
