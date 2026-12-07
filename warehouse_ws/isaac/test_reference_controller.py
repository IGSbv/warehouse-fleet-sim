"""Batch acceptance test for the privileged simulation teacher."""

from __future__ import annotations

import argparse
import os

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=32)
parser.add_argument("--max-steps", type=int, default=900)
parser.add_argument("--min-clear-success", type=float, default=0.90)
parser.add_argument("--min-obstacle-success", type=float, default=0.75)
parser.add_argument("--max-collision-rate", type=float, default=0.10)
parser.add_argument("--stage", choices=("both", "clear", "dynamic_obstacle"), default="both")
parser.add_argument("--debug", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main() -> int:
    import torch
    from env_cfg import WarehouseNavEnvCfg
    from warehouse_env import WarehouseNavEnv

    cfg = WarehouseNavEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 2027
    env = WarehouseNavEnv(cfg)
    results = []
    try:
        stage_specs = (("clear", 0.0), ("dynamic_obstacle", 1.0))
        if args.stage != "both":
            stage_specs = tuple(spec for spec in stage_specs if spec[0] == args.stage)
        for name, probability in stage_specs:
            env.cfg.obstacle_probability = probability
            observations, _ = env.reset()
            env.episode_length_buf.zero_()
            active = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
            successes = collisions = timeouts = 0
            for step in range(1, args.max_steps + 1):
                actions = env._teacher_actions()
                if args.debug and (step == 1 or step % 90 == 0):
                    distance = torch.linalg.vector_norm(
                        env._goal_w[:, :2] - env.robot.data.root_pos_w[:, :2], dim=1
                    )
                    front = env._lidar_ranges()[:, env._front_lidar_indices].amin(dim=1)
                    print(
                        f"debug stage={name} step={step} active={int(active.sum())} "
                        f"distance_mean={distance[active].mean().item():.3f} "
                        f"front_mean={front[active].mean().item():.3f} "
                        f"linear_action_mean={actions[active, 0].mean().item():.3f} "
                        f"angular_action_mean={actions[active, 1].mean().item():.3f}",
                        flush=True,
                    )
                observations, _reward, terminated, timed_out, _extras = env.step(actions)
                newly_done = active & (terminated | timed_out)
                successes += int(torch.count_nonzero(newly_done & env._terminal_success).item())
                collisions += int(torch.count_nonzero(newly_done & env._terminal_collision).item())
                timeouts += int(torch.count_nonzero(newly_done & timed_out).item())
                active[newly_done] = False
                if not torch.any(active):
                    break
            timeouts += int(torch.count_nonzero(active).item())
            result = {
                "stage": name,
                "success_rate": successes / args.num_envs,
                "collision_rate": collisions / args.num_envs,
                "timeouts": timeouts,
                "steps": step,
            }
            results.append(result)
            print(result, flush=True)
    finally:
        env.close()

    if args.stage != "both":
        result = results[0]
        passed = (
            result["success_rate"] >= (
                args.min_clear_success if args.stage == "clear" else args.min_obstacle_success
            )
            and result["collision_rate"] <= args.max_collision_rate
        )
        print("SUCCESS: privileged teacher acceptance passed" if passed else "FAILED: privileged teacher acceptance failed", flush=True)
        return 0 if passed else 2

    clear, obstacle = results
    passed = (
        clear["success_rate"] >= args.min_clear_success
        and obstacle["success_rate"] >= args.min_obstacle_success
        and clear["collision_rate"] <= args.max_collision_rate
        and obstacle["collision_rate"] <= args.max_collision_rate
    )
    print("SUCCESS: privileged teacher acceptance passed" if passed else "FAILED: privileged teacher acceptance failed", flush=True)
    return 0 if passed else 2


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
