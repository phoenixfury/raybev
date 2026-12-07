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
from raybev.near24_centers import neighborhood_loss, neighborhood_targets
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


def test_neighborhood_preserves_center_owners_and_ranks_closest_proposal():
    cfg = Near24Config(bev_resolution=.25)
    boxes = torch.tensor([[.11, .11, 0., 4., 2., 2., 0., 0.],
                          [-.40, .11, 0., 4., 2., 2., 0., 0.]])
    exact = make_targets([boxes], cfg, return_class_ids=True)
    targets, neighbors = neighborhood_targets(exact)
    primary, adjacent, owner, _, offset = neighbors
    b, r, c = primary
    nb, nr, nc = adjacent
    assert len(set(zip(nb.tolist(), nr.tolist(), nc.tolist()))) == len(nb)
    assert not targets[2][nb, 0, nr, nc].any() and not targets[4][nb, 0, nr, nc].any()
    torch.testing.assert_close(targets[2], exact[2])
    decoded = 24. - (torch.stack((nr, nc), 1) + .5 + offset) * cfg.bev_resolution
    torch.testing.assert_close(decoded, boxes[owner, :2], atol=2.e-6, rtol=0.)

    outputs = tuple(torch.zeros(1, channels, cfg.bev_height, cfg.bev_width)
                    for channels in OUTPUT_CHANNELS.values())
    outputs[1][b, :, r, c] = exact[1][b, :2, r, c] + 2.
    outputs[1][nb, :, nr, nc] = offset
    outputs[-1].requires_grad_()
    _, rank = neighborhood_loss(outputs, targets, neighbors, cfg)
    rank.backward()
    assert (outputs[-1].grad[b, 0, r, c] > 0).all()
    assert (outputs[-1].grad[nb, 0, nr, nc] < 0).all()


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


def test_heavy_score_calibration_uses_post_nms_confidence():
    from raybev.near24 import apply_heavy_score_floor
    from raybev.near24_heavy_protocol import calibrate_heavy_scores

    predictions = np.array([
        [2, 0, 0, 6, 2, 2, 0, 3, .6, 0],
        [6, 0, 0, 6, 2, 2, 0, 3, .4, 0],
        [0, 0, 0, 4, 2, 2, 0, 0, .2, 0],
    ], dtype=np.float32)
    truth = predictions[:1, :8].copy()
    floors, report = calibrate_heavy_scores([(predictions, truth)])
    assert floors == (float(predictions[1, 8]), 0.)
    assert report['classes']['truck']['matched'] == 1
    assert report['classes']['truck']['false_positives'] == 0
    filtered, = apply_heavy_score_floor([predictions], floors)
    np.testing.assert_array_equal(filtered, predictions[[0, 2]])


def test_heavy_route_decoded_score_distinguishes_subtype_and_center_error():
    from raybev.near24_heavy_route_v2_training import _decoded_supervision, RegionSupervision
    from raybev.near24_heavy_route_v2_training import heavy_route_v2_region_loss

    truck = torch.tensor([[0., 0., 0., 8., 2., 2., 0., 3.]])
    proposals = truck.repeat(2, 1)[:, :7]
    proposals[1, 0] = 2.
    group, owner, error = _decoded_supervision(proposals, truck, torch.tensor([0]))
    assert group.tolist() == [0, 0]
    assert owner.tolist() == [0, 0]
    info = RegionSupervision(group, error, owner >= 0, torch.tensor([True, True]),
                             torch.tensor([0]), torch.tensor([1]))
    logits = torch.zeros(2, 4, requires_grad=True)
    *_, match_loss = heavy_route_v2_region_loss([logits], [info])
    match_loss.backward()
    assert logits.grad[0, 1] < 0 < logits.grad[0, 2]
    assert logits.grad[0, 3] < 0 < logits.grad[1, 3]


def test_heavy_center_refinement_learns_displacement_and_ignores_facing_flip():
    from raybev.near24_heavy_route import HeavyRegionClassifier
    from raybev.near24_heavy_route_v2_training import center_refinement_loss, center_refinement_samples

    cfg = Near24Config()
    truck = torch.tensor([[0., 0., 0., 8., 2., 2., .3, 3.]])
    decoded = truck.clone()
    decoded[0, 0] = 1.6
    boxes, targets = center_refinement_samples([decoded], [truck], cfg)
    torch.testing.assert_close(targets[0][0], torch.tensor([-1.6, 0.]))
    torch.testing.assert_close(targets[0][1], torch.zeros(2))
    head = HeavyRegionClassifier(in_channels=4, factorized=True, center_refinement=True)
    features = torch.randn(1, 4, cfg.bev_height, cfg.bev_width)
    shifts = head.center_shifts(features, boxes, cfg)
    torch.testing.assert_close(shifts[0], torch.zeros_like(shifts[0]))
    center_refinement_loss(shifts, targets).backward()
    assert head.center_refiner[-1].weight.grad.abs().sum() > 0

    torch.nn.init.normal_(head.center_refiner[-1].weight)
    reverse = boxes[0].clone()
    reverse[:, 6] += math.pi
    forward_shift, = head.center_shifts(features, boxes, cfg)
    reverse_shift, = head.center_shifts(features, [reverse], cfg)
    torch.testing.assert_close(forward_shift, reverse_shift, atol=4.e-4, rtol=1.e-3)
    assert torch.all(forward_shift.norm(dim=1) <= 2. + 1.e-6)


def test_joint_heavy_readout_preserves_one_box_per_peak_and_can_reject_shift():
    from raybev.near24_heavy_route import classify_heavy_candidates

    class Classifier:
        factorized = True

        def __call__(self, features, candidates, cfg, *, appearance):
            return [torch.tensor([
                [-80., 20., -20., -20., 2., -2.],
                [-80., 20., -20., -20., 0., -2.],
                [-80., 20., -20., -20., 1., -2.],
                [-80., 20., -20., -20., -2., 3.],
            ])]

    boxes = torch.zeros(4, 10)
    boxes[:, 0] = torch.tensor([1., 5., 2., 6.])
    routed, selected = classify_heavy_candidates(
        None, [boxes], Classifier(), Near24Config(), corrected_sources=[torch.tensor([0, 1])])
    assert routed[0][:, 7].tolist() == [3., 5.]
    assert selected[0][:, 0].tolist() == [1., 6.]


def test_joint_heavy_match_score_gradient_is_independent_of_auxiliary_gate():
    from raybev.near24_heavy_route_v2_training import RegionSupervision, heavy_route_v2_region_loss

    group = torch.tensor([1, 1])
    info = RegionSupervision(group, torch.tensor([.1, 1.]),
                             torch.tensor([True, True]), torch.tensor([True, True]),
                             torch.tensor([0]), torch.tensor([1]))
    logits = torch.zeros(2, 6, requires_grad=True)
    *_, loss = heavy_route_v2_region_loss([logits], [info])
    loss.backward()
    assert logits.grad[:, :4].count_nonzero() == 0
    assert logits.grad[0, 5] < 0 < logits.grad[1, 5]


def test_heavy_merge_center_guard_protects_distinct_heavy_centers():
    from raybev.near24_heavy_route import merge_heavy_route

    cfg = Near24Config()
    base = [torch.empty((0, 10))]
    route = [torch.tensor([
        [0., 0., 0., 9., 3., 3., 0., 3., .9, 0.],
        [1.5, 0., 0., 9., 3., 3., 0., 3., .8, 0.],
        [.25, 0., 0., 9., 3., 3., 0., 3., .7, 0.],
    ])]
    assert merge_heavy_route(base, route, cfg)[0][:, 0].tolist() == [0.]
    assert merge_heavy_route(base, route, cfg, center_guard=True)[0][:, 0].tolist() == [0., 1.5]


def test_heavy_bus_quota_replaces_one_generic_peak_without_altering_raw_objectness():
    from raybev.near24_heavy_route import heavy_route_candidates

    cfg = Near24Config()
    h, w = cfg.bev_height, cfg.bev_width
    outputs = tuple(torch.zeros((1, c, h, w)) for c in OUTPUT_CHANNELS.values())
    heavy = torch.full((1, 3, h, w), -30.)
    row, cols = h // 2, [w // 2, w // 2 + 10, w // 2 + 20]
    heavy[0, 0, row, cols] = torch.tensor([5., 4., 2.])
    heavy[0, 1, row, cols] = torch.tensor([10., 10., -10.])
    heavy[0, 2, row, cols] = torch.tensor([-10., -10., 10.])
    baseline, = heavy_route_candidates(outputs, heavy, cfg, max_candidates=2)
    routed, subtype = heavy_route_candidates(outputs, heavy, cfg, max_candidates=2, bus_quota=1,
                                              return_dense_subtype=True)
    torch.testing.assert_close(routed[0][0], baseline[0])
    torch.testing.assert_close(routed[0][1, 8], torch.tensor(2.).sigmoid())
    assert subtype[0][1, 1] > subtype[0][1, 0]


def test_kitti360_mixed_camera_projections():
    from raybev.geometry import Camera, project_fisheye

    k = np.array([[100., 0., 100.], [0., 100., 100.], [0., 0., 1.]])
    geometry = ("ARC_F", k, np.zeros(4), np.eye(4), 200, 200, "test")
    points = np.array([[1., 0., 2.], [0., 0., -2.]])
    pinhole = Camera(*geometry, projection="pinhole")
    uv, valid, _ = project_fisheye(points, pinhole)
    np.testing.assert_allclose(uv[0], [150., 100.])
    assert valid.tolist() == [True, False]
    mei = Camera(*geometry, projection="mei", xi=2.)
    uv, valid, _ = project_fisheye(points, mei)
    np.testing.assert_allclose(uv[0], [100. + 100. / (2. + 2. * np.sqrt(5.)), 100.])
    assert valid.tolist() == [True, False]


def test_kitti360_heavy_replay_preserves_coverage_and_caps_shared_frames():
    from collections import Counter
    from raybev.near24_training import Kitti360HeavySampler

    class Dataset:
        def __init__(self):
            self.rows, self.boxes, self.box_source_indices = [], [], []
            for frame in range(128):
                labels = ([3] if frame < 14 else []) + ([5] if 11 <= frame < 14 else [])
                drive = 'a' if frame < 12 else 'b'
                self.rows.append(dict(metainfo=dict(temporal_split='train', sequence_id=drive),
                                      annos=dict(gt_ids=[str(label) for label in labels])))
                self.boxes.append(torch.tensor([[0, 0, 0, 4, 2, 2, 0, label] for label in labels]))
                self.box_source_indices.append(list(range(len(labels))))

        def __len__(self):
            return len(self.rows)

    dataset = Dataset()
    samplers = [Kitti360HeavySampler(dataset, rank=rank, world_size=2, batch_size=8)
                for rank in range(2)]
    for sampler in samplers:
        assert sampler.track_counts == {'truck': 2, 'bus': 2}
        assert sampler.replay_counts == {'bus': 6, 'truck': 16}
        assert len(sampler) % 8 == 0
    draws = Counter(frame for sampler in samplers for frame in sampler)
    assert set(draws) == set(range(len(dataset)))
    assert max(draws.values()) == 3
    assert all(draws[frame] == 3 for frame in range(11, 14))
    original = list(samplers[0])
    samplers[0].set_epoch(1)
    assert list(samplers[0]) != original


def test_exact_kitti360_scoring_resolves_saturated_confidences_and_reports_support():
    from raybev.near24_heavy_protocol import calibrate_heavy_scores, exact_kitti360_heavy_report

    truck = [2., 0., 0., 6., 2., 2., 0., 3.]
    bus = [4., 0., 0., 8., 2., 2., 0., 5.]
    truth = [np.array([truck, bus], dtype=np.float32)]
    predictions = [np.array([truck + [.9998, 0.], [10., *truck[1:], .998, 0.]], dtype=np.float32)]
    report = exact_kitti360_heavy_report(predictions, truth, [[('val', 'truck'), ('val', 'bus')]])
    assert report['truck']['matched'] == 1
    assert report['truck']['false_positives'] == 0
    assert report['truck']['score_exclusive_floor'] == pytest.approx(.998)
    assert report['bus']['distinct_tracks'] == 1
    assert not report['bus']['selection_supported']
    _, calibration = calibrate_heavy_scores([(predictions[0], truth[0][:1])])
    assert not calibration['classes']['bus']['positive_support']
