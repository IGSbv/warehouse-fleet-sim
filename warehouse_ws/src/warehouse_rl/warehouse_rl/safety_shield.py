"""Deterministic LiDAR safety shield shared by ROS and Isaac certification."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class LidarSafetyShieldConfig:
    """Auditable geometric thresholds for the velocity-command shield."""

    stop_distance: float = 0.42
    slow_distance: float = 0.85
    safety_turn_speed: float = 0.65
    front_half_angle: float = 0.35
    side_inner_angle: float = 0.35
    side_outer_angle: float = 1.40
    robot_radius: float = 0.29
    collision_envelope_margin: float = 0.10
    enable_ttc: bool = False
    ttc_threshold: float = 0.80
    min_closing_speed: float = 0.05
    max_plausible_speed: float = 3.0  # Added: Upper bound filter for LiDAR artifacts
    history_length: int = 3           # Added: Buffer size for temporal smoothing

    def __post_init__(self) -> None:
        if self.stop_distance < 0.0:
            raise ValueError("stop_distance must be non-negative")
        if self.slow_distance <= self.stop_distance:
            raise ValueError("slow_distance must be greater than stop_distance")
        if self.safety_turn_speed < 0.0:
            raise ValueError("safety_turn_speed must be non-negative")
        if not 0.0 < self.front_half_angle <= self.side_inner_angle < self.side_outer_angle:
            raise ValueError("Require 0 < front angle <= side inner angle < side outer angle")
        if self.robot_radius <= 0.0 or self.collision_envelope_margin < 0.0:
            raise ValueError("robot_radius must be positive and envelope margin non-negative")
        if self.ttc_threshold <= 0.0 or self.min_closing_speed <= 0.0:
            raise ValueError("TTC threshold and minimum closing speed must be positive")
        if self.max_plausible_speed <= self.min_closing_speed:
            raise ValueError("max_plausible_speed must be strictly greater than min_closing_speed")
        if self.history_length < 2:
            raise ValueError("history_length must be at least 2 to calculate velocity")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

@dataclass(frozen=True)
class ShieldedVelocityCommand:
    linear_velocity: float
    angular_velocity: float
    front_clearance: float
    intervened: bool
    hard_stopped: bool
    ttc_emergency: bool
    envelope_emergency: bool
    minimum_ttc: float | None


def apply_lidar_safety_shield(
    linear_velocity: float,
    angular_velocity: float,
    ranges: np.ndarray,
    angles: np.ndarray,
    max_linear_speed: float,
    config: LidarSafetyShieldConfig,
    history_buffer: np.ndarray | None = None,
    head_index: int = 0,
    delta_time_s: float | None = None,
) -> ShieldedVelocityCommand:
    """Throttle, stop, and clearance-steer one differential-drive command.

    This is the production algorithm.  Both the ROS node and Isaac evaluator
    call this function; certification therefore tests the deployed control
    composition rather than an independently reimplemented approximation.
    """

    ranges = np.asarray(ranges, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float32)
    if ranges.ndim != 1 or angles.ndim != 1 or ranges.shape != angles.shape or ranges.size == 0:
        raise ValueError("ranges and angles must be equally sized, non-empty 1-D arrays")
    if not np.isfinite(ranges).all() or not np.isfinite(angles).all():
        raise ValueError("ranges and angles must be finite")
    if max_linear_speed <= 0.0:
        raise ValueError("max_linear_speed must be positive")

    envelope_radius = config.robot_radius + config.collision_envelope_margin
    envelope_emergency = bool(np.any(ranges <= envelope_radius))
    ttc_emergency = False
    minimum_ttc: float | None = None
    if config.enable_ttc and history_buffer is not None:
        history_buffer = np.asarray(history_buffer, dtype=np.float32)
        if history_buffer.ndim != 2 or history_buffer.shape[1] != ranges.size:
            raise ValueError("history_buffer must be a 2D array matching the 1-D scan length")
        if not np.isfinite(history_buffer).all():
            raise ValueError("history_buffer must be finite")
        if delta_time_s is None or not np.isfinite(delta_time_s) or delta_time_s <= 0.0:
            raise ValueError("A positive finite delta_time_s is required with history_buffer")
        
        # 1. Temporal Filter: Calculate moving average closing speed over the buffer
        total_delta = np.zeros_like(ranges)
        for i in range(1, config.history_length):
            idx_curr = (head_index - i + 1) % config.history_length
            idx_prev = (head_index - i) % config.history_length
            total_delta += (history_buffer[idx_prev] - history_buffer[idx_curr])
        
        avg_closing_speed = (total_delta / (config.history_length - 1)) / float(delta_time_s)
        
        # 2. Plausibility Mask: Filter out LiDAR edge-artifacts and noise
        valid_speed_mask = (avg_closing_speed >= config.min_closing_speed) & (avg_closing_speed <= config.max_plausible_speed)
        filtered_speed = avg_closing_speed * valid_speed_mask
        
        # 3. Spatial Clustering: Require two adjacent rays to confirm a physical threat
        left_neighbor = np.roll(filtered_speed, shift=1)
        right_neighbor = np.roll(filtered_speed, shift=-1)
        cluster_mask = (filtered_speed > 0) & ((left_neighbor > 0) | (right_neighbor > 0))
        
        # 4. Time-To-Collision Calculation (only applied to valid clusters)
        time_to_collision = np.full(ranges.shape, np.inf, dtype=np.float32)
        clearance_to_envelope = np.maximum(ranges - envelope_radius, 0.0)
        time_to_collision[cluster_mask] = clearance_to_envelope[cluster_mask] / filtered_speed[cluster_mask]
        
        minimum_ttc = float(np.min(time_to_collision))
        ttc_emergency = minimum_ttc < config.ttc_threshold

    # A closing threat on any ray or an intrusion anywhere in the circular
    # footprint envelope is an emergency stop, not merely a frontal throttle.
    # Stop rotation as well so the chassis cannot sweep into a lateral object.
    if envelope_emergency or ttc_emergency:
        front = ranges[np.abs(angles) <= config.front_half_angle]
        front_clearance = float(np.min(front)) if front.size else 0.0
        return ShieldedVelocityCommand(
            0.0,
            0.0,
            front_clearance,
            True,
            True,
            ttc_emergency,
            envelope_emergency,
            minimum_ttc,
        )

    front = ranges[np.abs(angles) <= config.front_half_angle]
    front_clearance = float(np.min(front)) if front.size else 0.0
    if front_clearance >= config.slow_distance:
        return ShieldedVelocityCommand(
            float(linear_velocity), float(angular_velocity), front_clearance,
            False, False, False, False, minimum_ttc,
        )

    left = ranges[(angles >= config.side_inner_angle) & (angles <= config.side_outer_angle)]
    right = ranges[(angles <= -config.side_inner_angle) & (angles >= -config.side_outer_angle)]
    left_clearance = float(np.min(left)) if left.size else 0.0
    right_clearance = float(np.min(right)) if right.size else 0.0
    shielded_angular = (
        config.safety_turn_speed if left_clearance >= right_clearance else -config.safety_turn_speed
    )
    speed_scale = float(np.clip(
        (front_clearance - config.stop_distance)
        / (config.slow_distance - config.stop_distance),
        0.0,
        1.0,
    ))
    shielded_linear = min(float(linear_velocity), max_linear_speed * speed_scale)
    return ShieldedVelocityCommand(
        shielded_linear,
        shielded_angular,
        front_clearance,
        True,
        front_clearance <= config.stop_distance,
        False,
        False,
        minimum_ttc,
    )
