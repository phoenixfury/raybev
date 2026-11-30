import math
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from prepare_near24_annotations import prepare_split
from raybev.detection import make_targets
from raybev.near24 import OUTPUT_CHANNELS, Near24Config, decode_near24, near24_loss
from raybev.near24_lift import PackedLift, ReferenceLift
from raybev.near24_metrics import center_precision_sweep, evaluate_near24


def test_prepare_radius_uses_baselink_and_preserves_track_alignment(tmp_path):
    calibration = np.eye(4)
    calibration[0, 3] = 5.
    raw = np.array([[18., 0, 0, 2, 2, 2, 0], [19.5, 0, 0, 2, 2, 2, 0], [14., 18., 0, 2, 2, 2, 0]])
    for split, ids in [('train', [12, 13]), ('val', [12])]:
        path = tmp_path / f'{split}.pkl'
        frame = dict(token=split, metainfo=dict(temporal_split=split, sequence_id='seq'),
                     annos=dict(gt_boxes=raw, gt_names=np.array(['car', 'bus', 'van']),
                                gt_ids=np.array([12, 13, 14]), gt_mesh=np.array(['a', 'b', 'c'])))
        path.write_bytes(pickle.dumps({'data_list': [frame]}))
        derived, report, tokens = prepare_split(path, split, calibration, 'source calibration hash')
        assert tokens == {split}
        targets = derived['data_list'][0]['annos']
        assert targets['gt_ids'].tolist() == ids
        assert targets['gt_mesh'].tolist() == ['a', 'b'][:len(ids)]
        np.testing.assert_array_equal(targets['gt_boxes'], raw[:len(ids)])
        assert report['classes']['bus']['center_outside_square'] == 1
        if split == 'train':
            assert targets['gt_ignore'].tolist() == [False, True]
        else:
            assert 'gt_ignore' not in targets


@pytest.mark.parametrize('resolution', [.20, .25])
def test_targets_and_decoded_heading_respect_range(resolution):
    cfg = Near24Config(bev_resolution=resolution).validate()
    h, w = cfg.bev_height, cfg.bev_width
    labels = torch.tensor([[0., 0., 0., 4., 2., 2., math.pi, 0.],
                           [20., 20., 0., 4., 2., 2., 0., 0.]])
    targets = make_targets([labels], cfg, return_class_ids=True)
    assert targets[2].sum() == 1
    assert not targets[4][0, 0, 0, 0]
    raw = {name: torch.zeros(1, c, h, w) for name, c in OUTPUT_CHANNELS.items()}
    raw['obj'].fill_(-30.)
    for row, column in ((0, 0), (h//2, w//2)):
        raw['cls'][0, 0, row, column] = 5.
        raw['obj'][0, 0, row, column] = 12.
        raw['axis'][0, 1, row, column] = 1.
        raw['front'][0, 1, row, column] = -1.
    outputs = tuple(value.requires_grad_() for value in raw.values())
    boxes = decode_near24(outputs, cfg)[0]
    assert boxes.shape == (1, 10)
    assert abs(float(boxes[0, 6])) == pytest.approx(math.pi)
    assert boxes[0, 9] > .7
    _, aligned = near24_loss(outputs, targets, cfg, facing_margin_weight=.25)
    flipped = tuple(-value if name == 'front' else value for name, value in zip(raw, outputs))
    _, reversed_front = near24_loss(flipped, targets, cfg, facing_margin_weight=.25)
    assert aligned['facing_margin'] == 0
    assert reversed_front['facing_margin'] > 0
    loss, _ = near24_loss(outputs, targets, cfg)
    loss.backward()
    assert torch.isfinite(loss) and all(output.grad is not None for output in outputs)


def test_full_resolution_packed_lift_matches_reference():
    cfg = Near24Config()
    calibration = ROOT / 'configs/canonical_fisheye_800x640.json'
    features = torch.randn(1, 4, 32, 80, 100, generator=torch.Generator().manual_seed(24))
    source = ReferenceLift(cfg, calibration)
    packed = PackedLift(cfg, calibration)
    with torch.inference_mode():
        actual = packed(list(features.unbind(1)))
        assert tuple(actual.shape) == (1, 103, 240, 240)
        torch.testing.assert_close(actual, source(features), atol=1.e-5, rtol=1.e-5)


def test_facing_mask_uses_regression_owner_and_preserves_axis_and_box_loss():
    cfg = Near24Config()
    boxes = torch.tensor([[.02, .02, 0., 4., 2., 2., 0., 3.],
                          [.10, .10, 0., 4., 2., 2., math.pi, 3.]])
    targets = make_targets([boxes], cfg, return_class_ids=True)
    masked = make_targets([boxes], cfg, return_class_ids=True, facing_weights=[[1., 0.]])
    assert masked[2].sum() == 1 and masked[5][masked[2]].item() == 0.
    for before, after in zip(targets, masked):
        torch.testing.assert_close(before, after)
    outputs = tuple(torch.zeros(1, c, cfg.bev_height, cfg.bev_width, requires_grad=True)
                    for c in OUTPUT_CHANNELS.values())
    _, original = near24_loss(outputs, targets, cfg)
    loss, parts = near24_loss(outputs, masked, cfg)
    assert original['heading_bin'] > 0 and parts['heading_bin'] == 0
    for name in ('heading_axis', 'objectness', 'center_classification', 'size_regression'):
        torch.testing.assert_close(parts[name], original[name])
    loss.backward()
    front = outputs[list(OUTPUT_CHANNELS).index('front')]
    assert front.grad is not None and torch.count_nonzero(front.grad) == 0


def test_pooling_rewrite_including_negative_padded_edges():
    values = -torch.rand(1, 2, 7, 9)
    smaller = F.max_pool2d(F.max_pool2d(values, 3, 1, 1), 3, 1, 1)
    torch.testing.assert_close(smaller, F.max_pool2d(values, 5, 1, 2), atol=0, rtol=0)


def test_neighbor_center_keeps_metric_target_and_avoids_other_centers():
    cfg = Near24Config()
    truck = torch.tensor([[.1, .1, 0., 8., 2.5, 3., .3, 3.]])
    normal = make_targets([truck], cfg, return_class_ids=True, facing_weights=[[0.]])
    moved = make_targets([truck], cfg, return_class_ids=True, facing_weights=[[0.]],
                         center_neighbors=[{0: (1, 0)}])
    _, _, row, col = moved[2].nonzero()[0]
    assert moved[2].sum() == 1 and (moved[0] == 1).sum() == 1
    assert moved[3][0, 0, row, col] == 3 and moved[5][0, 0, row, col] == 0
    dxy = moved[1][0, :2, row, col]
    center = 24. - (torch.tensor([row, col]) + .5 + dxy) * cfg.bev_resolution
    torch.testing.assert_close(center, truck[0, :2], atol=2.e-6, rtol=0.)
    torch.testing.assert_close(moved[1][0, 2:, row, col], normal[1][0, 2:, row - 1, col])

    car = torch.tensor([[-.1, .1, 0., 4., 2., 2., 0., 0.]])
    crowded = torch.cat((truck, car))
    a = make_targets([crowded], cfg, return_class_ids=True)
    b = make_targets([crowded], cfg, return_class_ids=True, center_neighbors=[{0: (1, 0)}])
    for original, protected in zip(a, b):
        torch.testing.assert_close(original, protected)


def test_center_precision_sweep_matches_operating_counts_across_radius_boundary():
    truth = [np.array([[20.1, 0., 0., 5., 2., 2., 0., 3.]], dtype=np.float32)]
    predictions = [np.array([[19.9, 0., 0., 5., 2., 2., 0., 3., .13, 1.],
                             [21.0, 0., 0., 5., 2., 2., 0., 3., .10, 1.],
                             [23.0, 0., 0., 5., 2., 2., 0., 3., .08, 1.]], dtype=np.float32)]
    report = evaluate_near24(predictions, truth)
    sweep = center_precision_sweep(predictions, truth)
    for split, by_class in sweep['splits'].items():
        observed = report[split]['joint']['classes']['truck']
        at = sweep['thresholds'].index(.1)
        assert by_class['truck']['matched'][at] == observed['matched_count'] == 1
        assert by_class['truck']['predicted'][at] == observed['prediction_count'] == 2


def test_verified_facing_likelihood_penalizes_reversed_sign_and_respects_masks():
    cfg = Near24Config()
    box = torch.tensor([[.1, .1, 0., 4., 2., 2., 0., 0.]])
    targets = make_targets([box], cfg, return_class_ids=True, facing_priority=[[1.]])
    masked = make_targets([box], cfg, return_class_ids=True, facing_priority=[[1.]], facing_weights=[[0.]])
    raw = {name: torch.zeros(1, count, cfg.bev_height, cfg.bev_width)
           for name, count in OUTPUT_CHANNELS.items()}
    raw['axis'][:, 1] = 1
    raw['front'][:, 1] = 1
    _, forward = near24_loss(tuple(raw.values()), targets, cfg, verified_facing_weight=1.)
    raw['front'] *= -1
    _, reverse = near24_loss(tuple(raw.values()), targets, cfg, verified_facing_weight=1.)
    _, uncertain = near24_loss(tuple(raw.values()), masked, cfg, verified_facing_weight=1.)
    assert reverse['verified_facing'] > forward['verified_facing'] > 0
    assert uncertain['verified_facing'] == 0


def test_near24_metrics_keep_localization_classification_and_flips_separate():
    truth = np.array([[21., 0, 0, 4, 2, 2, 0, 3], [5., 0, 0, 4, 2, 2, 0, 0]])
    predictions = np.column_stack((truth.copy(), [.9, .8], [.8, .9]))
    predictions[0, 7] = 4
    predictions[1, 6] = math.pi
    report = evaluate_near24([predictions], [truth], [[('a', '1'), ('a', '2')]])
    scores = report['center24']
    assert scores['geometry_matched_confusion']['counts_gt_rows_prediction_columns'][3][4] == 1
    assert scores['detection']['class_results']['car']['AP_by_distance']['0.25'] == pytest.approx(1.)
    assert scores['joint']['classes']['car']['heading_flip_rate'] == 1.
    assert scores['joint']['classes']['car']['joint_F1'] == 0.
    assert report['20_to_24m']['joint']['classes']['truck']['distinct_tracks'] == 1
