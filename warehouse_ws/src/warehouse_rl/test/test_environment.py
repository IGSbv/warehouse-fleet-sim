import unittest

import numpy as np

from warehouse_rl.environment import EnvironmentConfig, KinematicWarehouseEnv, observation_size


class EnvironmentTest(unittest.TestCase):
    def test_observation_contains_requested_state_fields(self):
        environment = KinematicWarehouseEnv(seed=3)
        observation, _info = environment.reset()
        self.assertEqual(observation.shape, (observation_size(environment.config),))
        self.assertEqual(observation.size, 77)
        np.testing.assert_array_equal(observation[-environment.config.lidar_bins:], 0.0)
        self.assertTrue(np.isfinite(observation).all())

    def test_collision_has_strong_negative_reward(self):
        environment = KinematicWarehouseEnv(seed=5)
        environment.reset()
        environment.position = environment.obstacles[0][0].copy()
        environment.previous_goal_distance = environment._goal_distance()
        _observation, reward, terminated, _truncated, info = environment.step([0.0, 0.0])
        self.assertTrue(terminated)
        self.assertTrue(info['collision'])
        self.assertLess(reward, -9.0)

    def test_goal_progress_is_rewarded(self):
        environment = KinematicWarehouseEnv(seed=9)
        environment.reset()
        environment.goal = environment.position + np.array([1.0, 0.0], dtype=np.float32)
        environment.previous_goal_distance = environment._goal_distance()
        _observation, reward, _terminated, _truncated, _info = environment.step([0.2, 0.0])
        self.assertGreater(reward, 0.0)
