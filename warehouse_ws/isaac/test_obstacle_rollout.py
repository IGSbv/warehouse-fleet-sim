"""Deterministic, privileged diagnostic for the moving-obstacle scenario.

This is a physics and geometry acceptance test, not a policy benchmark.  It
uses the obstacle pose to choose a collision-free side and then drives three
waypoints using only wheel-velocity actions.  Learned policies are evaluated
separately by ``evaluate_policy.py`` using policy observations only.
"""

from __future__ import annotations

import argparse
import os
from math import atan2

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--max-steps", type=int, default=900)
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
    cfg.seed = 17
    cfg.obstacle_probability = 1.0
    env = WarehouseNavEnv(cfg)
    try:
        env.reset()
        env.episode_length_buf.zero_()

        lane_y = -1.35
        root_state = env.robot.data.default_root_state[:1].clone()
        root_state[0, :3] = torch.tensor((-3.50, lane_y, 0.02), device=env.device)
        root_state[0, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=env.device)
        env.robot.write_root_pose_to_sim(root_state[:, :7])
        env.robot.write_root_velocity_to_sim(torch.zeros_like(root_state[:, 7:]))

        env._goal_w[0] = torch.tensor((-0.50, lane_y, 0.0), device=env.device)
        env._previous_goal_distance[0] = 3.0
        obstacle_x = -2.10
        obstacle_y = lane_y + 0.48
        obstacle_pose = env.dynamic_obstacle.data.default_root_state[:1].clone()
        obstacle_pose[0, :3] = torch.tensor((obstacle_x, obstacle_y, 0.225), device=env.device)
        env.dynamic_obstacle.write_root_pose_to_sim(obstacle_pose[:, :7])
        env._obstacle_center_y[0] = obstacle_y
        env._obstacle_velocity[0] = 0.0
        env._obstacle_velocity[0, 1] = 0.12
        env.dynamic_obstacle.write_root_velocity_to_sim(env._obstacle_velocity[:1])

        # Pass on the side opposite the obstacle while remaining inside the
        # rack collision proxies, then merge smoothly back onto the goal line.
        detour_y = lane_y - 0.53
        waypoints = torch.tensor(
            ((obstacle_x - 0.55, detour_y), (obstacle_x + 0.70, detour_y), (-0.50, lane_y)),
            device=env.device,
        )
        waypoint_index = 0
        for step in range(1, args.max_steps + 1):
            position = env.robot.data.root_pos_w[0, :2]
            target = waypoints[waypoint_index]
            target_delta_w = torch.zeros((1, 3), device=env.device)
            target_delta_w[0, :2] = target - position
            target_body = quat_apply_inverse(env.robot.data.root_quat_w, target_delta_w)
            target_distance = float(torch.linalg.vector_norm(target_delta_w[0, :2]).item())
            if target_distance <= 0.20 and waypoint_index < len(waypoints) - 1:
                waypoint_index += 1
                continue

            heading = atan2(float(target_body[0, 1]), float(target_body[0, 0]))
            angular = max(-1.15, min(1.15, 2.8 * heading))
            if abs(heading) >= 0.45:
                linear = 0.0
            else:
                linear = min(0.38, 0.75 * target_distance) * max(0.20, 1.0 - abs(heading) / 0.45)
            action = torch.tensor([[2.0 * linear / cfg.max_linear_speed - 1.0,
                                    angular / cfg.max_angular_speed]], device=env.device)
            _observations, _reward, terminated, timed_out, _extras = env.step(action)
            if step == 1 or step % 30 == 0:
                pose = env.robot.data.root_pos_w[0, :2].tolist()
                obstacle = env.dynamic_obstacle.data.root_pos_w[0, :2].tolist()
                separation = float(torch.linalg.vector_norm(
                    env.dynamic_obstacle.data.root_pos_w[0, :2] - env.robot.data.root_pos_w[0, :2]
                ).item())
                print(
                    f"STEP {step}: waypoint={waypoint_index + 1}/3 pose={pose} "
                    f"obstacle={obstacle} separation={separation:.3f}",
                    flush=True,
                )
            if bool(terminated[0].item()):
                if bool(env._terminal_success[0].item()):
                    print(f"SUCCESS: avoided moving obstacle and reached goal at step {step}", flush=True)
                    return 0
                print(f"FAILED: collision at step {step}", flush=True)
                return 2
            if bool(timed_out[0].item()):
                break
        print("FAILED: obstacle rollout timed out", flush=True)
        return 3
    finally:
        env.close()


if __name__ == "__main__":
    result = 1
    try:
        result = main()
    except BaseException:
        import traceback
        traceback.print_exc()
    if result:
        os._exit(result)
    app.close()
