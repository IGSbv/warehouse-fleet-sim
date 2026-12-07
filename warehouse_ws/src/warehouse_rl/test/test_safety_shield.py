import unittest

import numpy as np

from warehouse_rl.safety_shield import LidarSafetyShieldConfig, apply_lidar_safety_shield


class SafetyShieldTest(unittest.TestCase):
    def setUp(self):
        self.config = LidarSafetyShieldConfig()
        self.angles = np.linspace(-np.pi, np.pi, 36, endpoint=False, dtype=np.float32)

    def test_clear_scan_preserves_policy_command(self):
        result = apply_lidar_safety_shield(
            0.32, -0.20, np.full(36, 6.0, dtype=np.float32), self.angles, 0.45, self.config
        )
        self.assertFalse(result.intervened)
        self.assertFalse(result.hard_stopped)
        self.assertAlmostEqual(result.linear_velocity, 0.32)
        self.assertAlmostEqual(result.angular_velocity, -0.20)

    def test_close_hit_stops_and_turns_toward_clearer_side(self):
        ranges = np.full(36, 6.0, dtype=np.float32)
        # Inside the frontal stop threshold but just outside the circular
        # emergency envelope, so clearance steering remains active.
        ranges[np.abs(self.angles) <= self.config.front_half_angle] = 0.40
        ranges[(self.angles <= -self.config.side_inner_angle) &
               (self.angles >= -self.config.side_outer_angle)] = 0.70
        result = apply_lidar_safety_shield(0.40, 0.0, ranges, self.angles, 0.45, self.config)
        self.assertTrue(result.intervened)
        self.assertTrue(result.hard_stopped)
        self.assertEqual(result.linear_velocity, 0.0)
        self.assertEqual(result.angular_velocity, self.config.safety_turn_speed)

    def test_danger_zone_throttles_continuously(self):
        ranges = np.full(36, 6.0, dtype=np.float32)
        midpoint = 0.5 * (self.config.stop_distance + self.config.slow_distance)
        ranges[np.abs(self.angles) <= self.config.front_half_angle] = midpoint
        result = apply_lidar_safety_shield(0.45, 0.0, ranges, self.angles, 0.45, self.config)
        self.assertTrue(result.intervened)
        self.assertFalse(result.hard_stopped)
        self.assertAlmostEqual(result.linear_velocity, 0.225, places=6)

    def test_side_envelope_intrusion_hard_stops_all_motion(self):
        ranges = np.full(36, 6.0, dtype=np.float32)
        side_index = int(np.argmin(np.abs(self.angles - np.pi / 2.0)))
        ranges[side_index] = self.config.robot_radius + 0.05
        result = apply_lidar_safety_shield(0.40, 0.50, ranges, self.angles, 0.45, self.config)
        self.assertTrue(result.envelope_emergency)
        self.assertTrue(result.hard_stopped)
        self.assertEqual(result.linear_velocity, 0.0)
        self.assertEqual(result.angular_velocity, 0.0)

    def test_adjacent_low_ttc_rays_trigger_emergency_braking(self):
        config = LidarSafetyShieldConfig(enable_ttc=True)
        history = np.full((config.history_length, 36), 6.0, dtype=np.float32)
        rear_index = int(np.argmin(np.abs(np.abs(self.angles) - np.pi)))
        adjacent_index = (rear_index + 1) % self.angles.size
        for index in (rear_index, adjacent_index):
            history[:, index] = (1.80, 1.40, 1.00)
        current = history[2]
        result = apply_lidar_safety_shield(
            0.35,
            -0.40,
            current,
            self.angles,
            0.45,
            config,
            history_buffer=history,
            head_index=2,
            delta_time_s=0.20,
        )
        self.assertTrue(result.ttc_emergency)
        self.assertLess(result.minimum_ttc, config.ttc_threshold)
        self.assertEqual(result.linear_velocity, 0.0)
        self.assertEqual(result.angular_velocity, 0.0)

    def test_ttc_is_disabled_by_default(self):
        history = np.full((self.config.history_length, 36), 6.0, dtype=np.float32)
        history[:, 8] = (1.80, 1.40, 1.00)
        current = history[2]
        result = apply_lidar_safety_shield(
            0.35,
            0.0,
            current,
            self.angles,
            0.45,
            self.config,
            history_buffer=history,
            head_index=2,
            delta_time_s=0.10,
        )
        self.assertFalse(result.ttc_emergency)

    def test_receding_scan_does_not_trigger_ttc(self):
        config = LidarSafetyShieldConfig(enable_ttc=True)
        history = np.stack([
            np.full(36, 1.0, dtype=np.float32),
            np.full(36, 1.05, dtype=np.float32),
            np.full(36, 1.1, dtype=np.float32),
        ])
        current = history[2]
        result = apply_lidar_safety_shield(
            0.20,
            0.10,
            current,
            self.angles,
            0.45,
            config,
            history_buffer=history,
            head_index=2,
            delta_time_s=0.10,
        )
        self.assertFalse(result.ttc_emergency)
        self.assertFalse(result.envelope_emergency)
        self.assertFalse(result.intervened)

if __name__ == '__main__':
    unittest.main()
