"""Regression checks for the PPO-to-validation-to-autograd boundary, without Kit."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


# The CLI launches Kit at module scope. Load just these real function bodies
# so CPU regression tests don't launch a simulator or parse unittest flags.
source = Path(__file__).resolve().parents[1] / "train_ppo.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
functions = ast.Module(body=[
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {"_actor_actions", "evaluate_actor", "_candidate_improves"}
], type_ignores=[])
namespace = {"torch": torch}
exec(compile(functions, str(source), "exec"), namespace)
evaluate_actor = namespace["evaluate_actor"]
candidate_improves = namespace["_candidate_improves"]


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Linear(77, 2)
        self.actor_obs_normalizer = torch.nn.Identity()

    def get_actor_obs(self, observations):
        # Same group lookup performed by the installed RSL-RL actor.
        return torch.cat([observations["policy"]], dim=-1)


class SimulatorStub:
    num_envs = 2
    device = "cpu"

    def __init__(self, fail=False):
        self.cfg = SimpleNamespace(obstacle_probability=0.35)
        self.fail = fail
        self.resets = 0
        # Reproduce articulation buffers allocated during PPO inference.
        with torch.inference_mode():
            self.pose_buffer = torch.zeros(2, 3)
            self._last_terminal_distance = torch.zeros(2)
            self._terminal_success = torch.zeros(2, dtype=torch.bool)
            self._terminal_collision = torch.zeros(2, dtype=torch.bool)

    def reset(self):
        self.pose_buffer.zero_()  # Raises the reported error outside inference mode.
        self.resets += 1
        return {"policy": torch.zeros(2, 77)}, {}

    def step(self, actions):
        assert actions.shape == (2, 2)
        self.pose_buffer.add_(0.1)
        if self.fail:
            raise RuntimeError("simulated step failure")
        self._last_terminal_distance.fill_(0.19)
        self._terminal_success.fill_(True)
        self._terminal_collision.zero_()
        return (
            {"policy": torch.zeros(2, 77)}, torch.zeros(2),
            torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {},
        )


class ValidationRegressionTests(unittest.TestCase):
    def test_obstacle_candidate_can_trade_small_clear_drop_for_large_dynamic_gain(self):
        incumbent = {
            "clear": {"success_rate": 1.0, "collision_rate": 0.0},
            "dynamic_obstacle": {"success_rate": 0.20, "collision_rate": 0.80},
        }
        useful_candidate = {
            "clear": {"success_rate": 0.95, "collision_rate": 0.01},
            "dynamic_obstacle": {"success_rate": 0.70, "collision_rate": 0.25},
        }
        unsafe_candidate = {
            "clear": {"success_rate": 0.85, "collision_rate": 0.02},
            "dynamic_obstacle": {"success_rate": 0.80, "collision_rate": 0.15},
        }
        self.assertTrue(candidate_improves(useful_candidate, incumbent))
        self.assertFalse(candidate_improves(unsafe_candidate, incumbent))

    def test_reset_step_repeat_and_training_gradients(self):
        policy, environment = Actor(), SimulatorStub()
        for _ in range(2):
            result = evaluate_actor(policy, environment, max_steps=2, seed=31)
            for stage in result.values():
                self.assertEqual(stage["success_rate"], 1.0)
                self.assertEqual(stage["collision_rate"], 0.0)
                self.assertAlmostEqual(stage["mean_terminal_distance_m"], 0.19, places=5)
        self.assertEqual(environment.resets, 4)
        self.assertEqual(environment.cfg.obstacle_probability, 0.35)
        self.assertTrue(policy.training)
        self.assertFalse(torch.is_inference_mode_enabled())
        # DAgger must be able to run autograd immediately after evaluation.
        policy.actor(torch.ones(2, 77)).square().mean().backward()
        self.assertIsNotNone(policy.actor.weight.grad)

    def test_exception_restores_modes(self):
        policy, environment = Actor().eval(), SimulatorStub(fail=True)
        with self.assertRaisesRegex(RuntimeError, "simulated step failure"):
            evaluate_actor(policy, environment, max_steps=2, seed=31)
        self.assertFalse(policy.training)
        self.assertFalse(torch.is_inference_mode_enabled())
        self.assertEqual(environment.cfg.obstacle_probability, 0.35)


if __name__ == "__main__":
    unittest.main()
