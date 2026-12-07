#!/usr/bin/env python3
"""Keep reviewed labels for existing TRAIN tokens when adding new bags."""
import argparse
import pickle
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('combined', type=Path)
    parser.add_argument('reviewed', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.combined.open('rb') as stream:
        merged = pickle.load(stream)
    with args.reviewed.open('rb') as stream:
        reviewed = pickle.load(stream)
    labels = {}
    for row in reviewed['data_list']:
        if row['metainfo'].get('temporal_split') != 'train':
            raise ValueError('Reviewed overlay must contain only TRAIN')
        token = str(row['token'])
        if token in labels:
            raise ValueError(f'Duplicate reviewed TRAIN token {token}')
        labels[token] = row
    matches = 0
    seen = set()
    for row in merged['data_list']:
        token = str(row['token'])
        if token in seen or row['metainfo'].get('temporal_split') != 'train':
            raise ValueError('Combined TRAIN must have unique tokens and no validation samples')
        seen.add(token)
        prior = labels.get(token)
        if prior is None:
            continue
        if row['metainfo']['sequence_id'] != prior['metainfo']['sequence_id']:
            raise ValueError(f'Conflicting sequence for token {token}')
        row['annos'] = prior['annos']
        matches += 1
    if matches != len(labels):
        raise ValueError(f'Combined TRAIN is missing {len(labels) - matches} reviewed tokens')
    if 'near24_annotations' in reviewed:
        merged['near24_annotations'] = reviewed['near24_annotations']
    with args.output.open('xb') as stream:
        pickle.dump(merged, stream, protocol=4)
    print(f'Preserved labels for {matches} reviewed TRAIN samples. '
          f'Kept {len(merged["data_list"]) - matches} additional TRAIN samples.')


if __name__ == '__main__':
    main()
