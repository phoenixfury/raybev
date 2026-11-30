import math

import numpy as np

from raybev.near24_refinement import Near24Refiner, apply_refinement


def box(x, yaw, score=.12):
    return np.array([[x, 2., .8, 4.5, 1.8, 1.6, yaw, 0, score, .2]], dtype=np.float32)


def test_moving_heading_uses_ego_compensated_position_and_stays_causal():
    tracker = Near24Refiner()
    for index in range(4):
        # World motion is +6 m/s and the ego vehicle follows at +2 m/s.
        current = box(6 + 2 * index, math.pi)
        evidence = tracker.update(current, 'drive', index * 500_000_000, (index, 0., 0.))
        result = apply_refinement(current, evidence, heading='motion', unconfirmed_scale=.7)
        np.testing.assert_array_equal(result[:, :6], current[:, :6])
        if index == 0:
            assert result[0, 8] < .10 and abs(result[0, 6]) > 3.
        if index >= 2:
            assert abs(result[0, 6]) < 1.e-5 and result[0, 8] == current[0, 8]


def test_stationary_center_support_and_missing_pose_fallback():
    tracker = Near24Refiner()
    for index in range(4):
        offset = .5 * index
        jitter = .4 if index == 3 else 0.
        current = box(10. - offset + jitter, math.pi)
        evidence = tracker.update(current, 'drive', index * 500_000_000, (offset, 0., 0.))
    refined = apply_refinement(current, evidence, center='stationary', heading='course')
    assert abs(refined[0, 0] - 8.5) < abs(current[0, 0] - 8.5)
    assert refined[0, 6] == current[0, 6]
    for pose in (None, (1.5, 0., 0.)):
        evidence = tracker.update(current, 'other drive', 4_000_000_000, pose)
        np.testing.assert_array_equal(apply_refinement(current, evidence, center=True, heading='course'),
                                      current)
