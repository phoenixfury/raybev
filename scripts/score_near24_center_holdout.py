#!/usr/bin/env python3
"""Score a trained near24 checkpoint on a separately labeled set of drives."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raybev.near24 import decode_near24, load_checkpoint
from raybev.near24_metrics import center_precision_sweep, evaluate_near24, track_keys
from raybev.rosa_dataset import RosaCombinedDataset, load_annotations
from raybev.yolo26 import sha256


def identities(rows):
    sequences = set()
    tokens = set()
    for row in rows:
        sequences.add(str(row['metainfo']['sequence_id']))
        tokens.add(str(row['token']))
    return sequences, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'root', 'holdout-ann', 'training-ann', 'previous-val-ann', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new score report')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    source = args.checkpoint.parent / 'source_calibration.json'
    canonical = args.checkpoint.parent / 'canonical_calibration.json'
    model, state = load_checkpoint(args.checkpoint, canonical)
    sources = ((args.training_ann, 'train_annotations_sha256'),
               (args.previous_val_ann, 'val_annotations_sha256'))
    known_sequences, known_tokens = set(), set()
    for path, key in sources:
        if sha256(path) != state['provenance'][key]:
            raise ValueError(f'{path} differs from the checkpoint provenance')
        sequences, tokens = identities(load_annotations(path)['data_list'])
        known_sequences.update(sequences)
        known_tokens.update(tokens)
    heldout = load_annotations(args.holdout_ann)['data_list']
    sequences, tokens = identities(heldout)
    if (not heldout or len(tokens) != len(heldout) or sequences & known_sequences or tokens & known_tokens or
            any(row['metainfo'].get('temporal_split') != 'val' for row in heldout)):
        raise ValueError('Require unique VAL tokens and drives disjoint from TRAIN and previous VAL')
    if sha256(source) != state['provenance']['source_calibration_sha256']:
        raise ValueError('Source calibration differs from the checkpoint')
    dataset = RosaCombinedDataset(args.root, args.holdout_ann.resolve(), calibration=source,
                                  canonical_calibration=canonical, cfg=model.cfg)
    if not any(len(boxes) for boxes in dataset.boxes):
        raise ValueError('Require verified 3D labels inside the 24 m circle')
    model.to(args.device)
    predictions = []
    with torch.inference_mode():
        for index in range(len(dataset)):
            images, _, _ = dataset[index]
            outputs = tuple(output.cpu() for output in model(images[None].to(args.device)))
            predictions.append(decode_near24(outputs, model.cfg)[0].numpy())
            if (index + 1) % 100 == 0:
                print(f'{index + 1}/{len(dataset)}', flush=True)
    truth = [boxes.numpy() for boxes in dataset.boxes]
    result = dict(checkpoint_sha256=sha256(args.checkpoint), checkpoint_epoch=state['epoch'],
                  holdout_sha256=sha256(args.holdout_ann), frames=len(dataset), sequences=sorted(sequences),
                  metrics=evaluate_near24(predictions, truth, track_keys(dataset)),
                  center_precision_sweep=center_precision_sweep(predictions, truth))
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
