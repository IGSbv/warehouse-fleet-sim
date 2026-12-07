"""Predictive dynamic-obstacle guard shared by the classical and RL controllers.

The static warehouse (shelf rows and walls) is known exactly, so every LiDAR
return that it does not explain belongs to something that can move: another
robot or a person.  This module

1. turns those returns into tracked obstacles with a velocity estimate
   (``ObstacleTracker``), and
2. filters each velocity command (``DynamicGuard.filter``) by simulating a
   few candidate motions over a short horizon against the predicted motion of
   tracked obstacles and of fleet peers, and picking the most useful motion
   that does not drive the robot's footprint into anything.

The guard only ever slows, stops, turns in place, or backs away slowly.  It is
applied *after* each controller's own safety logic (for RL: after the
certified static LiDAR shield, whose source and parameters are unchanged), so
it cannot make a command less conservative than that logic allowed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import atan2, cos, hypot, inf, pi, sin
from typing import Sequence

import numpy as np

from .grid_map import STATIC_RECTANGLES

ROBOT_HALF_LENGTH = 0.29
ROBOT_HALF_WIDTH = 0.23
ROBOT_CIRCUMRADIUS = hypot(ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH)
LIDAR_OFFSET_X = 0.12  # laser_link is 0.12 m ahead of base_footprint

Point = tuple[float, float]


@dataclass(frozen=True)
class DynamicGuardConfig:
    horizon_s: float = 2.0
    step_s: float = 0.1
    obstacle_margin: float = 0.15     # required predicted gap to a person/unknown obstacle
    robot_margin: float = 0.10        # required predicted gap to another fleet robot
    min_planning_speed: float = 0.20  # speed assumed for "go" when the command is slower
    reverse_speed: float = 0.12
    rear_clearance_required: float = 0.70  # laser-measured range behind the robot
    turn_check_s: float = 0.8
    # LiDAR obstacle extraction and tracking
    max_range: float = 6.0
    static_filter_distance: float = 0.12
    cluster_gap: float = 0.30
    min_obstacle_radius: float = 0.22
    max_obstacle_radius: float = 0.45
    track_gate: float = 0.70
    track_timeout_s: float = 0.6
    velocity_window_s: float = 0.8
    min_velocity_span_s: float = 0.25
    stationary_speed: float = 0.08
    max_obstacle_speed: float = 2.0
    peer_filter_radius: float = 0.50
    peer_timeout_s: float = 1.0


@dataclass
class Agent:
    """Something the robot must not drive into, with a motion prediction."""

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 0.25
    ident: str = ''
    is_robot: bool = False
    path: Sequence[Point] | None = None  # predicted along this path at ``speed``
    speed: float = 0.0

    def __post_init__(self) -> None:
        self._track = None
        if self.path and self.speed > 0.02:
            self._track = _Polyline((self.x, self.y), self.path)

    def position_at(self, t: float) -> Point:
        if self._track is not None:
            x, y, _ = self._track.pose_at(self.speed * t, 0.0)
            return x, y
        return self.x + self.vx * t, self.y + self.vy * t

    @property
    def moving(self) -> bool:
        return (self._track is not None) or hypot(self.vx, self.vy) > 0.02


@dataclass(frozen=True)
class GuardDecision:
    linear: float
    angular: float
    mode: str                 # go | slow | turn | stop | reverse
    reason: str = ''
    blockers: tuple[Point, ...] = ()   # positions of stationary agents in the way
    stopped_for_s: float = 0.0


# ------------------------------------------------------------------ geometry
def footprint_gap(px: float, py: float, pose: tuple[float, float, float],
                  half: tuple[float, float] = (ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH)) -> float:
    """Signed distance from a point to the robot rectangle (negative inside)."""
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    dx, dy = px - x, py - y
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ox, oy = abs(lx) - half[0], abs(ly) - half[1]
    if ox <= 0.0 and oy <= 0.0:
        return max(ox, oy)
    return hypot(max(ox, 0.0), max(oy, 0.0))


class _Polyline:
    def __init__(self, start: Point, waypoints: Sequence[Point]):
        points = [start] + [tuple(p) for p in waypoints]
        self.points = points
        self.lengths = [0.0]
        for a, b in zip(points, points[1:]):
            self.lengths.append(self.lengths[-1] + hypot(b[0] - a[0], b[1] - a[1]))

    def pose_at(self, distance: float, default_yaw: float) -> tuple[float, float, float]:
        points, lengths = self.points, self.lengths
        if len(points) == 1 or lengths[-1] <= 1e-9:
            return points[0][0], points[0][1], default_yaw
        distance = min(max(distance, 0.0), lengths[-1])
        for i in range(1, len(points)):
            if lengths[i] >= distance and lengths[i] - lengths[i - 1] > 1e-9:
                a, b = points[i - 1], points[i]
                f = (distance - lengths[i - 1]) / (lengths[i] - lengths[i - 1])
                return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]),
                        atan2(b[1] - a[1], b[0] - a[0]))
        a, b = points[-2], points[-1]
        return b[0], b[1], atan2(b[1] - a[1], b[0] - a[0])


def remaining_path(position: Point, path: Sequence[Point], lookahead: int = 40) -> list[Point]:
    """The part of ``path`` still ahead of ``position`` (nearest-vertex projection)."""
    if not path:
        return []
    best = min(range(len(path)), key=lambda i: hypot(path[i][0] - position[0], path[i][1] - position[1]))
    if best + 1 < len(path):
        a, b = path[best], path[best + 1]
        # Already past the nearest vertex towards the next one?
        if (b[0] - a[0]) * (position[0] - a[0]) + (b[1] - a[1]) * (position[1] - a[1]) > 0.0:
            best += 1
    return list(path[best:best + lookahead])


def _static_distance(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    best = np.full(px.shape, inf)
    for xmin, xmax, ymin, ymax in STATIC_RECTANGLES:
        dx = np.maximum(np.maximum(xmin - px, 0.0), px - xmax)
        dy = np.maximum(np.maximum(ymin - py, 0.0), py - ymax)
        best = np.minimum(best, np.hypot(dx, dy))
    return best


# ------------------------------------------------------------------ tracking
@dataclass
class _Track:
    ident: int
    x: float
    y: float
    radius: float
    last_seen: float
    history: deque = field(default_factory=deque)
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1


class ObstacleTracker:
    """Clusters LiDAR returns the static map cannot explain and tracks them."""

    def __init__(self, config: DynamicGuardConfig = DynamicGuardConfig()):
        self.config = config
        self.tracks: list[_Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks = []

    def extract(self, pose: tuple[float, float, float], ranges: np.ndarray, angles: np.ndarray,
                peers: Sequence[Point] = ()) -> list[tuple[float, float, float]]:
        """Return (x, y, radius) world-frame clusters of non-static returns."""
        cfg = self.config
        x, y, yaw = pose
        lx, ly = x + LIDAR_OFFSET_X * cos(yaw), y + LIDAR_OFFSET_X * sin(yaw)
        ranges = np.asarray(ranges, dtype=np.float64)
        angles = np.asarray(angles, dtype=np.float64)
        valid = np.isfinite(ranges) & (ranges > 0.05) & (ranges < cfg.max_range)
        if not np.any(valid):
            return []
        index = np.nonzero(valid)[0]
        px = lx + ranges[index] * np.cos(yaw + angles[index])
        py = ly + ranges[index] * np.sin(yaw + angles[index])
        keep = _static_distance(px, py) > cfg.static_filter_distance
        for peer_x, peer_y in peers:
            keep &= np.hypot(px - peer_x, py - peer_y) > cfg.peer_filter_radius
        index, px, py = index[keep], px[keep], py[keep]
        if index.size == 0:
            return []
        clusters: list[list[int]] = [[0]]
        for k in range(1, index.size):
            if hypot(px[k] - px[k - 1], py[k] - py[k - 1]) <= cfg.cluster_gap:
                clusters[-1].append(k)
            else:
                clusters.append([k])
        # The scan wraps at +/-pi: merge the last cluster into the first.
        if len(clusters) > 1 and hypot(px[0] - px[-1], py[0] - py[-1]) <= cfg.cluster_gap:
            clusters[0] = clusters.pop() + clusters[0]
        result = []
        for members in clusters:
            cx, cy = float(np.mean(px[members])), float(np.mean(py[members]))
            if len(members) >= 2:
                extent = hypot(px[members[-1]] - px[members[0]], py[members[-1]] - py[members[0]])
            else:
                extent = 0.0
            radius = min(max(0.5 * extent, cfg.min_obstacle_radius), cfg.max_obstacle_radius)
            # A LiDAR only sees the near side of a body: move the centroid of
            # the visible arc back by ~half a radius, away from the sensor.
            dx, dy = cx - lx, cy - ly
            norm = hypot(dx, dy)
            if norm > 1e-6:
                cx += 0.5 * radius * dx / norm
                cy += 0.5 * radius * dy / norm
            result.append((cx, cy, radius))
        return result

    def update(self, stamp: float, pose: tuple[float, float, float], ranges: np.ndarray,
               angles: np.ndarray, peers: Sequence[Point] = ()) -> list[Agent]:
        cfg = self.config
        detections = self.extract(pose, ranges, angles, peers)
        unmatched = set(range(len(detections)))
        for track in sorted(self.tracks, key=lambda t: -t.hits):
            dt = max(0.0, stamp - track.last_seen)
            predicted = (track.x + track.vx * dt, track.y + track.vy * dt)
            best, best_distance = None, cfg.track_gate
            for k in unmatched:
                distance = hypot(detections[k][0] - predicted[0], detections[k][1] - predicted[1])
                if distance < best_distance:
                    best, best_distance = k, distance
            if best is None:
                continue
            unmatched.discard(best)
            track.x, track.y, track.radius = detections[best]
            track.last_seen = stamp
            track.hits += 1
            track.history.append((stamp, track.x, track.y))
            while track.history and stamp - track.history[0][0] > cfg.velocity_window_s:
                track.history.popleft()
            track.vx, track.vy = self._velocity(track.history)
        for k in unmatched:
            x, y, radius = detections[k]
            self.tracks.append(_Track(self._next_id, x, y, radius, stamp, deque([(stamp, x, y)])))
            self._next_id += 1
        self.tracks = [t for t in self.tracks if stamp - t.last_seen <= cfg.track_timeout_s]
        return self.agents(stamp)

    def _velocity(self, history: deque) -> tuple[float, float]:
        cfg = self.config
        if len(history) < 3 or history[-1][0] - history[0][0] < cfg.min_velocity_span_s:
            return 0.0, 0.0
        samples = np.asarray(history, dtype=np.float64)
        t = samples[:, 0] - samples[:, 0].mean()
        denominator = float(np.dot(t, t))
        if denominator <= 1e-9:
            return 0.0, 0.0
        vx = float(np.dot(t, samples[:, 1] - samples[:, 1].mean()) / denominator)
        vy = float(np.dot(t, samples[:, 2] - samples[:, 2].mean()) / denominator)
        speed = hypot(vx, vy)
        if speed < cfg.stationary_speed:
            return 0.0, 0.0
        if speed > cfg.max_obstacle_speed:
            vx, vy = vx * cfg.max_obstacle_speed / speed, vy * cfg.max_obstacle_speed / speed
        return vx, vy

    def agents(self, stamp: float) -> list[Agent]:
        return [Agent(t.x + t.vx * max(0.0, stamp - t.last_seen),
                      t.y + t.vy * max(0.0, stamp - t.last_seen),
                      t.vx, t.vy, t.radius, ident=f'obstacle_{t.ident}')
                for t in self.tracks if stamp - t.last_seen <= self.config.track_timeout_s]


# ------------------------------------------------------------------ decision
@dataclass(frozen=True)
class _Outcome:
    fault_time: float      # first predicted conflict caused by our own motion toward the agent
    any_time: float        # first predicted conflict of any kind
    min_gap: float
    fault_agent: Agent | None = None


class DynamicGuard:
    """Per-robot tracker + command filter.  Not thread-safe (one ROS executor)."""

    def __init__(self, config: DynamicGuardConfig = DynamicGuardConfig()):
        self.config = config
        self.tracker = ObstacleTracker(config)
        self.obstacles: list[Agent] = []
        self._stopped_since: float | None = None
        self.last_decision: GuardDecision | None = None

    def on_scan(self, stamp: float, pose: tuple[float, float, float], ranges: np.ndarray,
                angles: np.ndarray, peers: Sequence[Point] = ()) -> None:
        self.obstacles = self.tracker.update(stamp, pose, ranges, angles, peers)

    def reset(self) -> None:
        self.tracker.reset()
        self.obstacles = []
        self._stopped_since = None

    def filter(self, stamp: float, pose: tuple[float, float, float], linear: float, angular: float,
               path_ahead: Sequence[Point], peers: Sequence[Agent] = (),
               rear_clearance: float = inf) -> GuardDecision:
        cfg = self.config
        agents = [a for a in list(self.obstacles) + list(peers)
                  if hypot(a.x - pose[0], a.y - pose[1]) < 4.0]
        decision = self._decide(pose, linear, angular, path_ahead, agents, rear_clearance)
        if abs(linear) <= 0.02 and abs(angular) <= 0.05 and decision.mode == 'go':
            # The controller itself is holding (e.g. traffic hold): keep the
            # stall timer running so a long wait can still trigger a replan.
            decision = GuardDecision(decision.linear, decision.angular, 'idle', decision.reason,
                                     self.last_decision.blockers if self.last_decision else (),
                                     0.0 if self._stopped_since is None else stamp - self._stopped_since)
            self.last_decision = decision
            return decision
        if decision.mode in ('stop', 'reverse', 'turn'):
            if self._stopped_since is None:
                self._stopped_since = stamp
            decision = GuardDecision(decision.linear, decision.angular, decision.mode, decision.reason,
                                     decision.blockers, stamp - self._stopped_since)
        else:
            self._stopped_since = None
        self.last_decision = decision
        return decision

    # -- candidate motions -------------------------------------------------
    def _decide(self, pose, linear, angular, path_ahead, agents, rear_clearance) -> GuardDecision:
        cfg = self.config
        if not agents:
            return GuardDecision(linear, angular, 'go')
        if linear > 0.02:
            go = self._evaluate_path(pose, max(linear, cfg.min_planning_speed), path_ahead, agents)
            if go.fault_time == inf:
                return GuardDecision(linear, angular, 'go')
            slow = self._evaluate_path(pose, max(0.5 * linear, 0.5 * cfg.min_planning_speed),
                                       path_ahead, agents)
            if slow.fault_time == inf:
                return GuardDecision(0.5 * linear, angular, 'slow',
                                     f'slowing for {go.fault_agent.ident}')
            reason_agent = go.fault_agent
        elif linear < -0.02:
            reverse = self._evaluate_unicycle(pose, linear, 0.0, agents)
            if reverse.fault_time == inf:
                return GuardDecision(linear, angular, 'go')
            reason_agent = reverse.fault_agent
        elif abs(angular) > 0.05:
            turn = self._evaluate_unicycle(pose, 0.0, angular, agents, cfg.turn_check_s)
            if turn.any_time == inf:
                return GuardDecision(0.0, angular, 'go')
            reason_agent = None
        else:
            # The controller itself is holding still: only intervene to back
            # away from something that is about to walk into the robot.
            stop = self._evaluate_unicycle(pose, 0.0, 0.0, agents)
            if stop.any_time < inf and rear_clearance >= cfg.rear_clearance_required:
                reverse = self._evaluate_unicycle(pose, -cfg.reverse_speed, 0.0, agents)
                if reverse.fault_time == inf and reverse.any_time > stop.any_time + 0.2:
                    return GuardDecision(-cfg.reverse_speed, 0.0, 'reverse', 'backing away')
            return GuardDecision(linear, angular, 'go')

        stop = self._evaluate_unicycle(pose, 0.0, 0.0, agents)
        blockers = tuple((a.x, a.y) for a in agents
                         if not a.moving and reason_agent is not None and a is reason_agent)
        reason = f'yielding to {reason_agent.ident}' if reason_agent is not None else 'yielding'
        if stop.any_time < inf and rear_clearance >= cfg.rear_clearance_required:
            reverse = self._evaluate_unicycle(pose, -cfg.reverse_speed, 0.0, agents)
            if reverse.fault_time == inf and reverse.any_time > stop.any_time + 0.2:
                return GuardDecision(-cfg.reverse_speed, 0.0, 'reverse',
                                     reason + ' (backing away)', blockers)
        if abs(angular) > 0.05 and stop.any_time == inf:
            turn = self._evaluate_unicycle(pose, 0.0, angular, agents, cfg.turn_check_s)
            if turn.any_time == inf:
                return GuardDecision(0.0, angular, 'turn', reason, blockers)
        return GuardDecision(0.0, 0.0, 'stop', reason, blockers)

    def _margin(self, agent: Agent) -> float:
        return self.config.robot_margin if agent.is_robot else self.config.obstacle_margin

    def _times(self, horizon: float | None = None) -> np.ndarray:
        horizon = self.config.horizon_s if horizon is None else horizon
        return np.arange(0.0, horizon + 1e-9, self.config.step_s)

    def _score(self, poses, headings, times, agents) -> _Outcome:
        fault_time, any_time, min_gap, fault_agent = inf, inf, inf, None
        for agent in agents:
            margin = self._margin(agent)
            for (x, y, yaw), heading, t in zip(poses, headings, times):
                ax, ay = agent.position_at(t)
                gap = footprint_gap(ax, ay, (x, y, yaw)) - agent.radius
                min_gap = min(min_gap, gap)
                if gap >= margin:
                    continue
                any_time = min(any_time, t)
                if (heading is not None and t < fault_time
                        and (heading[0] * (ax - x) + heading[1] * (ay - y)) > 0.0):
                    fault_time, fault_agent = t, agent
        return _Outcome(fault_time, any_time, min_gap, fault_agent)

    def _evaluate_path(self, pose, speed, path_ahead, agents) -> _Outcome:
        times = self._times()
        track = _Polyline((pose[0], pose[1]), path_ahead)
        poses, headings = [], []
        for t in times:
            x, y, yaw = track.pose_at(speed * t, pose[2])
            if t == 0.0:
                yaw = pose[2]
            poses.append((x, y, yaw))
            headings.append((cos(yaw), sin(yaw)) if track.lengths[-1] > speed * t + 1e-6 else None)
        return self._score(poses, headings, times, agents)

    def _evaluate_unicycle(self, pose, linear, angular, agents, horizon=None) -> _Outcome:
        times = self._times(horizon)
        x, y, yaw = pose
        poses, headings = [], []
        for t in times:
            if abs(angular) > 1e-6:
                yaw_t = yaw + angular * t
                xt = x + linear / angular * (sin(yaw_t) - sin(yaw))
                yt = y - linear / angular * (cos(yaw_t) - cos(yaw))
            else:
                yaw_t, xt, yt = yaw, x + linear * cos(yaw) * t, y + linear * sin(yaw) * t
            poses.append((xt, yt, yaw_t))
            if abs(linear) > 0.02:
                sign = 1.0 if linear > 0.0 else -1.0
                headings.append((sign * cos(yaw_t), sign * sin(yaw_t)))
            else:
                headings.append(None)
        return self._score(poses, headings, times, agents)


# ------------------------------------------------------------------ fleet peers
def robot_priority(robot_id: str) -> tuple[int, str]:
    """Lower tuple = higher right of way (robot_1 before robot_2 ...)."""
    digits = ''.join(ch for ch in robot_id.rsplit('_', 1)[-1] if ch.isdigit())
    return (int(digits) if digits else 10 ** 6, robot_id)


@dataclass
class PeerState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0
    stamp: float = -inf
    path: list[Point] = field(default_factory=list)


def peer_agents(own_id: str, peers: dict[str, PeerState], now: float,
                config: DynamicGuardConfig = DynamicGuardConfig()) -> list[Agent]:
    """Predict fleet peers.  Higher-priority robots are predicted along their
    published path (we must keep out of their way); lower-priority robots are
    predicted at constant velocity (they keep out of ours)."""
    agents = []
    own = robot_priority(own_id)
    for peer_id, state in peers.items():
        if peer_id == own_id or now - state.stamp > config.peer_timeout_s:
            continue
        speed = max(0.0, state.speed)
        if robot_priority(peer_id) < own and state.path:
            agents.append(Agent(state.x, state.y, radius=ROBOT_CIRCUMRADIUS, ident=peer_id,
                                is_robot=True, path=remaining_path((state.x, state.y), state.path),
                                speed=speed))
        else:
            agents.append(Agent(state.x, state.y, state.speed * cos(state.yaw),
                                state.speed * sin(state.yaw), ROBOT_CIRCUMRADIUS,
                                ident=peer_id, is_robot=True))
    return agents


def rear_clearance(ranges: np.ndarray, angles: np.ndarray, half_angle: float = 0.6) -> float:
    ranges = np.asarray(ranges, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float64)
    wrapped = np.abs(np.arctan2(np.sin(angles), np.cos(angles)))
    rear = ranges[(wrapped >= pi - half_angle) & np.isfinite(ranges) & (ranges > 0.05)]
    return float(np.min(rear)) if rear.size else inf
