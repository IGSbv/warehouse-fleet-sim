"""Deterministic closed-loop acceptance test for the Isaac Lab environment."""

from __future__ import annotations

import argparse
import os
from math import atan2

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Drive the physical differential robot to a fixed aisle goal.")
parser.add_argument("--max-steps", type=int, default=600)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main() -> int:
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    from env_cfg import WarehouseNavEnvCfg
    from warehouse_env import WarehouseNavEnv

    cfg = WarehouseNavEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = 11
    cfg.obstacle_probability = 0.0
    env = WarehouseNavEnv(cfg)
    try:
        env.reset()
        root_state = env.robot.data.default_root_state[:1].clone()
        root_state[0, :3] = torch.tensor((-3.5, -1.35, 0.02), device=env.device)
        root_state[0, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=env.device)
        env.robot.write_root_pose_to_sim(root_state[:, :7])
        env.robot.write_root_velocity_to_sim(torch.zeros_like(root_state[:, 7:]))
        env._goal_w[0] = torch.tensor((-1.0, -1.35, 0.0), device=env.device)
        env._previous_goal_distance[0] = 2.5
        obstacle_pose = env.dynamic_obstacle.data.default_root_state[:1].clone()
        obstacle_pose[0, :3] = torch.tensor((1.0, 1.35, 0.225), device=env.device)
        env.dynamic_obstacle.write_root_pose_to_sim(obstacle_pose[:, :7])
        env._obstacle_center_y[0] = 1.35

        for step in range(1, args.max_steps + 1):
            delta = env._goal_w - env.robot.data.root_pos_w
            goal_body = quat_apply_inverse(env.robot.data.root_quat_w, delta)
            distance = float(torch.linalg.vector_norm(delta[0, :2]).item())
            if distance <= cfg.goal_tolerance:
                position = env.robot.data.root_pos_w[0, :2].tolist()
                print(f"SUCCESS: goal reached at step {step - 1}; pose={position}; distance={distance:.3f} m", flush=True)
                return 0
            if bool(env._collision_mask()[0].item()):
                print(f"FAILED: collision at step {step - 1}; distance={distance:.3f} m", flush=True)
                return 2
            heading = atan2(float(goal_body[0, 1]), float(goal_body[0, 0]))
            speed = min(0.35, 0.7 * distance) * max(0.0, 1.0 - abs(heading) / 1.2)
            action = torch.tensor(
                [[2.0 * speed / cfg.max_linear_speed - 1.0,
                  max(-1.0, min(1.0, 2.0 * heading / cfg.max_angular_speed))]],
                dtype=torch.float32, device=env.device,
            )
            _observations, _reward, terminated, timed_out, extras = env.step(action)
            if bool(terminated[0].item()):
                success_rate = float(extras.get("log", {}).get("Episode/success_rate", 0.0))
                if success_rate >= 1.0:
                    print(f"SUCCESS: environment reported goal termination at step {step}", flush=True)
                    return 0
                print(f"FAILED: environment reported collision termination at step {step}", flush=True)
                return 2
            if bool(timed_out[0].item()):
                print(f"FAILED: environment timed out at step {step}", flush=True)
                return 3
            if step == 1 or step % 30 == 0:
                position = env.robot.data.root_pos_w[0, :2].tolist()
                print(f"STEP {step:04d}: pose={position}; distance={distance:.3f}; action={action[0].tolist()}", flush=True)
        print(f"FAILED: timeout after {args.max_steps} control steps", flush=True)
        return 3
    finally:
        env.close()


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        import traceback
        traceback.print_exc()
        print("FAILED: rollout raised an exception", flush=True)
    if code:
        os._exit(code)
    app.close()
