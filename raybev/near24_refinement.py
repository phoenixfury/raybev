"""Causal host-side hypotheses for near24 heading, confidence, and centers."""

from dataclasses import dataclass, field
import math

import numpy as np

from .config import CLASSES

VEHICLE_IDS = (0, 3, 4, 5)
SUPPORT_SCORE = .07


@dataclass
class Observation:
    time_ns: int
    xy: np.ndarray
    yaw: float
    size: np.ndarray
    confidence: float


@dataclass
class Track:
    history: list = field(default_factory=list)

    def append(self, observation):
        self.history.append(observation)
        self.history = [x for x in self.history[-6:]
                        if observation.time_ns - x.time_ns <= 3_000_000_000]


@dataclass
class Evidence:
    centers: np.ndarray
    stationary_centers: np.ndarray
    motion_yaw: np.ndarray
    course_yaw: np.ndarray
    consensus_yaw: np.ndarray
    confirmed: np.ndarray


def line_fit(history, target_time):
    """Fit motion in world coordinates using acquisition time."""
    times = np.array([(row.time_ns - target_time) * 1.e-9 for row in history])
    if len(times) < 3 or np.ptp(times) < .7:
        return None
    points = np.array([row.xy for row in history])
    design = np.column_stack((times, np.ones(len(times))))
    slope, offset = np.linalg.lstsq(design, points - points[-1], rcond=None)[0]
    residual = np.linalg.norm(design @ np.stack((slope, offset)) - (points - points[-1]), axis=1)
    if np.linalg.norm(slope) > 37.:
        return None
    return slope, offset + points[-1], float(np.sqrt((residual**2).mean())), float(np.ptp(times))


def predicted_xy(track, stamp):
    fit = line_fit(track.history, stamp)
    if fit and fit[2] <= .65:
        return fit[1], True
    if len(track.history) >= 2:
        a, b = track.history[-2:]
        dt = (b.time_ns - a.time_ns) * 1.e-9
        velocity = (b.xy - a.xy) / dt
        if np.linalg.norm(velocity) <= 35.:
            return b.xy + velocity * ((stamp - b.time_ns) * 1.e-9), True
    return track.history[-1].xy, False


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Near24Refiner:
    """Build evidence from current and previous detections without adding proposals."""

    def __init__(self):
        self.tracks = {label: [] for label in VEHICLE_IDS}
        self.previous = None

    def _assign(self, tracks, observations, stamp):
        costs = []
        for i, track in enumerate(tracks):
            last = track.history[-1]
            dt = (stamp - last.time_ns) * 1.e-9
            if not 0. < dt <= 1.30:
                continue
            point, extrapolated = predicted_xy(track, stamp)
            c, s = math.cos(last.yaw), math.sin(last.yaw)
            axes = np.array([[c, -s], [s, c]])
            for j, obs in enumerate(observations):
                if abs(math.cos(obs.yaw - last.yaw)) < math.cos(math.radians(40.)):
                    continue
                if (np.maximum(last.size / obs.size, obs.size / last.size) > 1.55).any():
                    continue
                distance = float(np.linalg.norm(obs.xy - point))
                along, cross = (obs.xy - last.xy) @ axes
                if extrapolated:
                    limit = 1.3 + .85 * dt
                    if distance <= limit:
                        costs.append((.65 * distance / limit, i, j))
                elif abs(cross) <= 1.12 and abs(along) <= 29. * dt + .5:
                    costs.append((.28 + .55 * abs(cross) / 1.12 +
                                  .55 * abs(along) / (29. * dt + .5), i, j))
        assigned = {}
        used = set()
        for _, i, j in sorted(costs):
            if i not in used and j not in assigned:
                assigned[j] = tracks[i]
                used.add(i)
        return assigned

    def update(self, detections, sequence, time_ns, pose):
        """Return current raw boxes plus optional center, heading and confirmation evidence."""
        raw = np.asarray(detections, dtype=np.float32).reshape(-1, 10)
        centers = raw[:, :2].copy()
        stationary_centers = centers.copy()
        headings = raw[:, 6].copy()
        course_headings = headings.copy()
        consensus_headings = headings.copy()
        confirmed = np.zeros(len(raw), dtype=bool)
        if self.previous is None or sequence != self.previous[0] or time_ns <= self.previous[1] or pose is None:
            for tracks in self.tracks.values():
                tracks.clear()
        self.previous = sequence, time_ns
        if pose is None:
            return Evidence(centers, stationary_centers, headings, course_headings, consensus_headings,
                            np.ones(len(raw), dtype=bool))
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        to_world = np.array([[c, s], [-s, c]])
        origin = np.array([x, y])
        for label, tracks in self.tracks.items():
            tracks[:] = [track for track in tracks
                         if time_ns - track.history[-1].time_ns <= 1_300_000_000]
            indices = np.flatnonzero((raw[:, 7] == label) & (raw[:, 8] >= SUPPORT_SCORE))
            observations = [Observation(time_ns, raw[i, :2] @ to_world + origin,
                                        wrap(raw[i, 6] + yaw), raw[i, 3:6], float(raw[i, 9]))
                            for i in indices]
            assigned = self._assign(tracks, observations, time_ns)
            for j, obs in enumerate(observations):
                i = indices[j]
                history = assigned.get(j)
                if history is None:
                    tracks.append(Track([obs]))
                    continue
                confirmed[i] = True
                prior = line_fit(history.history, time_ns)
                if prior and prior[2] <= .35:
                    innovation = prior[1] - obs.xy
                    length = float(np.linalg.norm(innovation))
                    if .0 < length <= .75:
                        refined = (obs.xy + innovation * min(.50, .25 / length) - origin) @ to_world.T
                        if np.linalg.norm(refined) < 24:
                            centers[i] = refined
                if len(history.history) >= 3:
                    points = np.array([row.xy for row in history.history])
                    median = np.median(points, axis=0)
                    innovation = median - obs.xy
                    if (np.linalg.norm(points - median, axis=1).max() <= .40 and
                            np.linalg.norm(innovation) <= .65):
                        refined = (obs.xy + .40 * innovation - origin) @ to_world.T
                        if np.linalg.norm(refined) < 24:
                            stationary_centers[i] = refined
                if obs.confidence < .30:
                    votes = [(math.cos(old.yaw - obs.yaw), old.confidence)
                             for old in history.history if old.confidence >= .20]
                    aligned = [(dot, weight) for dot, weight in votes if abs(dot) >= .90]
                    if len(aligned) >= 2 and sum(dot * weight for dot, weight in aligned) < (
                            -.60 * sum(weight for _, weight in aligned)):
                        consensus_headings[i] = wrap(raw[i, 6] + math.pi)
                history.append(obs)
                motion = line_fit(history.history, time_ns)
                if motion and motion[2] <= .45:
                    speed = float(np.linalg.norm(motion[0]))
                    if speed >= 3.5 and speed * motion[3] >= 3. and obs.confidence < .70:
                        course = math.atan2(motion[0][1], motion[0][0])
                        alignment = math.cos(obs.yaw - course)
                        if abs(alignment) >= math.cos(math.radians(25.)):
                            if alignment < 0:
                                headings[i] = wrap(raw[i, 6] + math.pi)
                            consensus_headings[i] = headings[i]
                            delta = wrap(course - yaw - headings[i])
                            course_headings[i] = wrap(headings[i] + .4 * delta)
        confirmed[~np.isin(raw[:, 7], VEHICLE_IDS)] = True
        return Evidence(centers, stationary_centers, headings, course_headings, consensus_headings, confirmed)


def apply_refinement(detections, evidence, *, heading=None, center=False, unconfirmed_scale=1.,
                     radial_bias=None):
    """Update selected fields while preserving the input and class IDs."""
    output = np.asarray(detections, dtype=np.float32).reshape(-1, 10).copy()
    if center == 'stationary':
        output[:, :2] = evidence.stationary_centers
    elif center:
        output[:, :2] = evidence.centers
    if radial_bias:
        cars = np.flatnonzero(output[:, 7] == 0)
        xy = output[cars, :2]
        radius = np.linalg.norm(xy, axis=1)
        delta = np.interp(radius, radial_bias['ranges_m'], radial_bias['correction_m'])
        corrected = xy + xy * (delta / np.maximum(radius, 1.e-6))[:, None]
        keep = np.linalg.norm(corrected, axis=1) < 24.
        output[cars[keep], :2] = corrected[keep]
    if heading:
        output[:, 6] = getattr(evidence, heading + '_yaw')
    if unconfirmed_scale != 1.:
        output[~evidence.confirmed, 8] *= unconfirmed_scale
    return output


def apply_profile(detections, evidence, profile):
    """Apply the same settings in offline replay and sequential inference."""
    if not profile:
        return detections
    fields = {k: v for k, v in profile.items() if k not in ('duplicates', 'thresholds')}
    output = apply_refinement(detections, evidence, **fields)
    if profile.get('duplicates'):
        import torch
        from .detection import rotated_bev_nms

        keep = rotated_bev_nms(torch.from_numpy(output), vehicle_duplicates=True)
        output = output[keep.numpy()]
    thresholds = profile.get('thresholds')
    if thresholds:
        limit = np.array([thresholds.get(CLASSES[int(label)], .10) for label in output[:, 7]],
                         dtype=np.float32)
        output = output[output[:, 8] >= limit]
    return output
