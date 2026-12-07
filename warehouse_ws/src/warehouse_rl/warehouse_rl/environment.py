"""Dependency-light warehouse navigation environment shared by PPO and Isaac Sim."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin

import numpy as np


@dataclass(frozen=True)
class EnvironmentConfig:
    lidar_bins: int = 36
    lidar_max_range: float = 6.0
    robot_radius: float = 0.29
    goal_tolerance: float = 0.20
    max_linear_speed: float = 0.45
    max_angular_speed: float = 1.50
    dt: float = 0.10
    episode_steps: int = 400


def observation_size(config: EnvironmentConfig = EnvironmentConfig()) -> int:
    """Original navigation state (41) followed by one delta per range bin."""
    return 2 + config.lidar_bins + 2 + 1 + config.lidar_bins


class KinematicWarehouseEnv:
    """Small deterministic fallback used for tests and PPO smoke training.

    Isaac Sim adapters should supply the same observation fields and reward
    semantics.  This makes policy export and ROS inference independent of the
    simulator installation.
    """

    def __init__(self, config: EnvironmentConfig = EnvironmentConfig(), seed: int | None = None):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.position = np.zeros(2, dtype=np.float32)
        self.yaw = 0.0
        self.velocity = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)
        self.battery = 1.0
        self.step_count = 0
        self.previous_goal_distance = 0.0
        self.obstacles: list[tuple[np.ndarray, float, np.ndarray]] = []
        self.previous_lidar_ranges: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.position = np.array([-4.8, -4.2], dtype=np.float32)
        self.yaw = 0.0
        self.velocity[:] = 0.0
        self.goal = np.array([self.rng.uniform(-3.8, 3.8), self.rng.uniform(-4.0, 4.0)], dtype=np.float32)
        self.battery = 1.0
        self.step_count = 0
        self.previous_lidar_ranges = None
        # Static shelf-end proxy plus a moving circular obstacle.
        self.obstacles = [
            (np.array([-1.0, -2.7], dtype=np.float32), 0.45, np.zeros(2, dtype=np.float32)),
            (np.array([0.0, -3.7], dtype=np.float32), 0.25, np.array([0.0, 0.30], dtype=np.float32)),
        ]
        self.previous_goal_distance = self._goal_distance()
        return self.observation(), {'goal_distance': self.previous_goal_distance}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float32)
        linear = float(np.clip(action[0], 0.0, self.config.max_linear_speed))
        angular = float(np.clip(action[1], -self.config.max_angular_speed, self.config.max_angular_speed))
        self.yaw += angular * self.config.dt
        self.position += np.array([cos(self.yaw), sin(self.yaw)], dtype=np.float32) * linear * self.config.dt
        self.velocity[:] = (linear, angular)
        self.battery = max(0.0, self.battery - 0.00015 * (1.0 + linear))
        self.step_count += 1
        self._advance_obstacles()
        distance = self._goal_distance()
        collision = self._collision()
        success = distance <= self.config.goal_tolerance
        truncated = self.step_count >= self.config.episode_steps
        # Dense progress, collision, arrival, smooth steering, and time cost.
        reward = 2.5 * (self.previous_goal_distance - distance) - 0.02 * angular * angular - 0.01
        if collision:
            reward -= 10.0
        if success:
            reward += 10.0
        self.previous_goal_distance = distance
        return self.observation(), float(reward), collision or success, truncated, {
            'collision': collision, 'success': success, 'goal_distance': distance,
        }

    def observation(self) -> np.ndarray:
        delta = self.goal - self.position
        goal_body = np.array([
            cos(self.yaw) * delta[0] + sin(self.yaw) * delta[1],
            -sin(self.yaw) * delta[0] + cos(self.yaw) * delta[1],
        ], dtype=np.float32)
        current_ranges = self._lidar_ranges()
        lidar_delta = (
            np.zeros_like(current_ranges)
            if self.previous_lidar_ranges is None
            else current_ranges - self.previous_lidar_ranges
        )
        self.previous_lidar_ranges = current_ranges.copy()
        normalized_velocity = np.array([
            self.velocity[0] / self.config.max_linear_speed,
            self.velocity[1] / self.config.max_angular_speed,
        ], dtype=np.float32)
        base_state = np.concatenate((
            goal_body / self.config.lidar_max_range,
            current_ranges / self.config.lidar_max_range,
            normalized_velocity,
            np.array([self.battery], dtype=np.float32),
        ))
        return np.concatenate((
            base_state,
            lidar_delta / self.config.lidar_max_range,
        )).astype(np.float32)

    def _goal_distance(self) -> float:
        return float(np.linalg.norm(self.goal - self.position))

    def _collision(self) -> bool:
        return any(np.linalg.norm(position - self.position) <= radius + self.config.robot_radius
                   for position, radius, _velocity in self.obstacles)

    def _advance_obstacles(self) -> None:
        updated = []
        for position, radius, velocity in self.obstacles:
            next_position = position + velocity * self.config.dt
            next_velocity = velocity.copy()
            if abs(next_position[1]) > 4.3:
                next_velocity[1] *= -1.0
            updated.append((next_position, radius, next_velocity))
        self.obstacles = updated

    def _lidar_ranges(self) -> np.ndarray:
        angles = np.linspace(-np.pi, np.pi, self.config.lidar_bins, endpoint=False)
        distances = np.full(self.config.lidar_bins, self.config.lidar_max_range, dtype=np.float32)
        for index, relative_angle in enumerate(angles):
            direction = np.array([cos(self.yaw + relative_angle), sin(self.yaw + relative_angle)], dtype=np.float32)
            for center, radius, _velocity in self.obstacles:
                offset = center - self.position
                projection = float(np.dot(offset, direction))
                discriminant = projection * projection - (float(np.dot(offset, offset)) - radius * radius)
                if projection > 0.0 and discriminant >= 0.0:
                    distances[index] = min(distances[index], projection - float(np.sqrt(discriminant)))
        return np.clip(distances, 0.0, self.config.lidar_max_range)
