"""Verify that the deployable LiDAR observation resolves each dynamic obstacle."""

from __future__ import annotations

import argparse
import os

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=64)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main() -> int:
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    from env_cfg import WarehouseNavEnvCfg
    from warehouse_env import WarehouseNavEnv

    cfg = WarehouseNavEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 3031
    cfg.obstacle_probability = 1.0
    env = WarehouseNavEnv(cfg)
    try:
        env.reset()
        stop = torch.zeros((args.num_envs, 2), device=env.device)
        stop[:, 0] = -1.0
        # Allow tracked mesh transforms and the ray caster to update after reset.
        for _ in range(3):
            env.step(stop)
        delta_body = quat_apply_inverse(
            env.robot.data.root_quat_w,
            env.dynamic_obstacle.data.root_pos_w - env.robot.data.root_pos_w,
        )
        bearing = torch.atan2(delta_body[:, 1], delta_body[:, 0])
        distance = torch.linalg.vector_norm(delta_body[:, :2], dim=1)
        ray_index = torch.round((bearing + torch.pi) / torch.deg2rad(
            torch.tensor(10.0, device=env.device)
        )).long() % 36
        ranges = env._lidar_ranges()[:, :36]
        measured = ranges.gather(1, ray_index.unsqueeze(1)).squeeze(1)
        expected_surface = (distance - 0.225).clamp_min(0.0)
        range_error = (measured - expected_surface).abs()
        detected = range_error <= 0.40

        forward_ranges = ranges[:, 12:25]
        nearest_index = forward_ranges.argmin(dim=1) + 12
        nearest_angle = torch.deg2rad(nearest_index.float() * 10.0 - 180.0)
        side_resolved = torch.sign(nearest_angle) == torch.sign(bearing)
        detection_rate = float(detected.float().mean().item())
        side_rate = float(side_resolved.float().mean().item())
        print(
            f"dynamic_detection_rate={detection_rate:.4f}; side_resolution_rate={side_rate:.4f}; "
            f"mean_expected_range={expected_surface.mean().item():.3f}; "
            f"mean_measured_range={measured.mean().item():.3f}; "
            f"mean_abs_error={range_error.mean().item():.3f}",
            flush=True,
        )
        passed = detection_rate >= 0.95 and side_rate >= 0.90
        print("SUCCESS: LiDAR obstacle observability passed" if passed else "FAILED: LiDAR obstacle observability failed", flush=True)
        return 0 if passed else 2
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
