"""Real-time, visible Isaac Sim rollout for the exported warehouse policy.

The script presents deterministic clear-aisle and dynamic-obstacle scenarios
with one robot.  It is a visual diagnostic, not a certification substitute;
``evaluate_policy.py`` remains the batch acceptance gate.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import sys
import time
import types
from pathlib import Path

import numpy as np

# The full GUI experience eagerly imports Isaac Lab's optional HDF5 recorder.
# This rollout never records datasets, and the installed h5py native wheel
# conflicts with Kit's HDF5 DLL on Windows. Keep the unused recorder importable
# without loading h5py; ONNX itself runs in a separate companion process below.
_h5py_shim = types.ModuleType("h5py")
_h5py_shim.__spec__ = importlib.machinery.ModuleSpec("h5py", loader=None)
_h5py_shim.File = type("UnusedH5File", (), {})
_h5py_shim.Group = type("UnusedH5Group", (), {})
sys.modules.setdefault("h5py", _h5py_shim)

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Show deterministic warehouse-policy rollouts in Isaac Sim.")
parser.add_argument("--model", type=Path, required=True, help="Exported warehouse_policy.onnx file.")
parser.add_argument(
    "--weights",
    type=Path,
    default=None,
    help="Extracted NumPy actor weights; defaults to <model>.weights.npz.",
)
parser.add_argument(
    "--scenario",
    choices=("clear", "dynamic_obstacle", "both"),
    default="both",
    help="Scenario to display.",
)
parser.add_argument("--max_steps", type=int, default=900, help="Maximum 30 Hz control steps per scenario.")
parser.add_argument("--intro_seconds", type=float, default=4.0, help="Stationary preview before each rollout.")
parser.add_argument("--result_seconds", type=float, default=3.0, help="Pause between scenario rollouts.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app


def main() -> int:
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    from env_cfg import WarehouseNavEnvCfg
    from warehouse_env import WarehouseNavEnv

    model_path = args.model.resolve()
    weights_path = args.weights.resolve() if args.weights else model_path.with_suffix(".weights.npz")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Missing {weights_path}; run extract_onnx_mlp.py against the selected ONNX model first."
        )
    archive = np.load(weights_path)
    layers = [
        (archive["0_weight"], archive["0_bias"]),
        (archive["2_weight"], archive["2_bias"]),
        (archive["4_weight"], archive["4_bias"]),
        (archive["6_weight"], archive["6_bias"]),
    ]

    def infer(policy_observation: np.ndarray) -> np.ndarray:
        actions = policy_observation
        for index, (weight, bias) in enumerate(layers):
            actions = actions @ weight.T + bias
            if index + 1 < len(layers):
                actions = np.where(actions >= 0.0, actions, np.expm1(actions))
        actions = actions.astype(np.float32, copy=False)
        if actions.shape != (1, 2) or not np.isfinite(actions).all():
            raise RuntimeError(f"Invalid policy action from extracted actor: shape={actions.shape}")
        return actions

    cfg = WarehouseNavEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = 2026
    cfg.viewer.eye = (4.8, -8.2, 5.6)
    cfg.viewer.lookat = (-2.1, -1.35, 0.0)
    cfg.viewer.origin_type = "world"
    env = WarehouseNavEnv(cfg)

    goal_marker = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/World/Visuals/PolicyGoal",
            markers={
                "goal": sim_utils.CylinderCfg(
                    radius=0.22,
                    height=0.025,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.05, 0.95, 0.18),
                        emissive_color=(0.02, 0.35, 0.05),
                    ),
                )
            },
        )
    )

    start_x, goal_x, lane_y = -3.65, -0.65, -1.35
    env_id = torch.tensor([0], dtype=torch.long, device=env.device)
    stop_action = torch.tensor([[-1.0, 0.0]], dtype=torch.float32, device=env.device)
    control_period = cfg.decimation * cfg.sim.dt

    def configure_scenario(stage: str, obstacle_moving: bool) -> dict:
        """Place the robot, goal, and obstacle at deterministic world poses."""
        observations, _ = env.reset()
        origin = env.scene.env_origins[0]

        robot_state = env.robot.data.default_root_state[env_id].clone()
        robot_state[:, :3] = origin + torch.tensor(
            [start_x, lane_y, 0.02], dtype=torch.float32, device=env.device
        )
        robot_state[:, 3:7] = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=env.device
        )
        env.robot.write_root_pose_to_sim(robot_state[:, :7], env_id)
        env.robot.write_root_velocity_to_sim(torch.zeros_like(robot_state[:, 7:]), env_id)
        env.robot.write_joint_state_to_sim(
            env.robot.data.default_joint_pos[env_id],
            env.robot.data.default_joint_vel[env_id],
            None,
            env_id,
        )

        env._lane_y[env_id] = lane_y
        env._goal_w[env_id] = origin + torch.tensor(
            [goal_x, lane_y, 0.015], dtype=torch.float32, device=env.device
        )
        goal_marker.visualize(translations=env._goal_w)

        obstacle_state = env.dynamic_obstacle.data.default_root_state[env_id].clone()
        obstacle_y = lane_y + 0.48 if obstacle_moving else -lane_y
        obstacle_state[:, :3] = origin + torch.tensor(
            [-2.15, obstacle_y, 0.225], dtype=torch.float32, device=env.device
        )
        obstacle_state[:, 3:7] = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=env.device
        )
        env.dynamic_obstacle.write_root_pose_to_sim(obstacle_state[:, :7], env_id)
        env._obstacle_center_y[env_id] = obstacle_y
        env._obstacle_velocity[env_id] = 0.0
        if obstacle_moving:
            env._obstacle_velocity[env_id, 1] = -0.14
        env.dynamic_obstacle.write_root_velocity_to_sim(env._obstacle_velocity[env_id], env_id)

        env._actions[env_id] = 0.0
        env._spin_steps[env_id] = 0.0
        env._battery[env_id] = 1.0
        env.episode_length_buf[env_id] = 0
        env._terminal_success[env_id] = False
        env._terminal_collision[env_id] = False
        env._previous_goal_distance[env_id] = torch.linalg.vector_norm(
            env._goal_w[env_id, :2] - robot_state[:, :2], dim=-1
        )

        # Advance a few stopped frames so PhysX, sensors, and the viewport all
        # observe the teleported deterministic state before policy control.
        env._obstacle_velocity[env_id] = 0.0
        for _ in range(12):
            observations, *_ = env.step(stop_action)
        print(
            f"SCENARIO START: {stage} | start=({start_x:.2f}, {lane_y:.2f}) "
            f"goal=({goal_x:.2f}, {lane_y:.2f})",
            flush=True,
        )
        return observations

    def preview(seconds: float) -> None:
        frames = max(1, int(seconds / control_period))
        for _ in range(frames):
            frame_start = time.perf_counter()
            env.step(stop_action)
            remaining = control_period - (time.perf_counter() - frame_start)
            if remaining > 0.0:
                time.sleep(remaining)

    def run_stage(stage: str) -> dict:
        moving = stage == "dynamic_obstacle"
        observations = configure_scenario(stage, moving)
        preview(args.intro_seconds)
        if moving:
            env._obstacle_velocity[env_id, 1] = -0.14
            env.dynamic_obstacle.write_root_velocity_to_sim(env._obstacle_velocity[env_id], env_id)

        result = "TIMEOUT"
        final_distance = float("nan")
        steps = 0
        for steps in range(1, args.max_steps + 1):
            frame_start = time.perf_counter()
            policy_obs = observations["policy"].detach().cpu().numpy().astype(np.float32)
            actions = infer(policy_obs)
            observations, _reward, terminated, timed_out, _extras = env.step(
                torch.from_numpy(actions).to(env.device)
            )
            if steps == 1 or steps % 30 == 0:
                position = env.robot.data.root_pos_w[0]
                distance = torch.linalg.vector_norm(env._goal_w[0, :2] - position[:2]).item()
                print(
                    f"{stage}: t={steps * control_period:5.1f}s "
                    f"x={position[0].item():+.3f} y={position[1].item():+.3f} "
                    f"goal_distance={distance:.3f}m action={actions[0].tolist()}",
                    flush=True,
                )
            if bool((terminated | timed_out)[0].item()):
                final_distance = env._last_terminal_distance[0].item()
                if bool(env._terminal_success[0].item()):
                    result = "SUCCESS"
                elif bool(env._terminal_collision[0].item()):
                    result = "COLLISION"
                else:
                    result = "TIMEOUT"
                break
            remaining = control_period - (time.perf_counter() - frame_start)
            if remaining > 0.0:
                time.sleep(remaining)

        print(
            f"SCENARIO RESULT: {stage}={result}; steps={steps}; "
            f"final_distance={final_distance:.3f}m",
            flush=True,
        )
        return {"scenario": stage, "result": result, "steps": steps, "final_distance_m": final_distance}

    stages = [args.scenario] if args.scenario != "both" else ["clear", "dynamic_obstacle"]
    results = []
    try:
        with torch.inference_mode():
            for index, stage in enumerate(stages):
                results.append(run_stage(stage))
                if index + 1 < len(stages):
                    configure_scenario(stages[index + 1], stages[index + 1] == "dynamic_obstacle")
                    preview(args.result_seconds)
            preview(args.result_seconds)
    finally:
        env.close()

    print(f"VISUAL ROLLOUT COMPLETE: {results}", flush=True)
    return 0


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except BaseException:
        import traceback

        traceback.print_exc()
    finally:
        simulation_app.close()
    raise SystemExit(exit_code)
