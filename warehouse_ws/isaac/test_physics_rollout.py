"""Deterministic physical wheel-drive diagnostic for the warehouse robot.

This test deliberately bypasses the RL policy and commands both wheel joints
at a constant velocity.  It validates the URDF-to-USD collision/contact setup
before expensive PPO training is started.
"""

from __future__ import annotations

import argparse
import os

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Verify PhysX wheel traction in WarehouseNavEnv.")
parser.add_argument("--target-x", type=float, default=-1.50)
parser.add_argument("--forward-speed", type=float, default=0.35, help="Desired body speed in m/s.")
parser.add_argument("--max-steps", type=int, default=900, help="60 Hz physics steps before timeout.")
parser.add_argument("--stall-window", type=int, default=120, help="Steps with negligible X progress before failure.")
parser.add_argument("--stall-epsilon", type=float, default=0.01)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main() -> int:
    import torch

    from env_cfg import WarehouseNavEnvCfg
    from warehouse_env import WarehouseNavEnv

    cfg = WarehouseNavEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = 7
    # Keep the dynamic obstacle in the opposite aisle for this drive-only test.
    cfg.obstacle_probability = 0.0
    env = WarehouseNavEnv(cfg)
    try:
        env.reset()
        # Eliminate reset randomization: this is a repeatable acceptance test
        # down the unobstructed lower aisle.
        root_state = env.robot.data.default_root_state[:1].clone()
        root_state[0, :3] = torch.tensor((-3.5, -1.35, 0.02), device=env.device)
        root_state[0, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=env.device)
        env.robot.write_root_pose_to_sim(root_state[:, :7])
        env.robot.write_root_velocity_to_sim(torch.zeros_like(root_state[:, 7:]))
        # Give contact constraints time to settle on the floor.
        for _ in range(30):
            env.scene.write_data_to_sim()
            env.sim.step()
            env.scene.update(env.physics_dt)

        left_ids, _ = env.robot.find_joints("left_wheel_joint")
        right_ids, _ = env.robot.find_joints("right_wheel_joint")
        wheel_speed = args.forward_speed / cfg.wheel_radius
        targets = torch.full((1, 1), wheel_speed, device=env.device)
        previous_x = float(env.robot.data.root_pos_w[0, 0].item())
        progress_x = previous_x
        progress_step = 0

        print(f"START x={previous_x:.4f}; target_x={args.target_x:.4f}; wheel_speed={wheel_speed:.3f}", flush=True)
        for step in range(1, args.max_steps + 1):
            env.robot.set_joint_velocity_target(targets, joint_ids=left_ids)
            env.robot.set_joint_velocity_target(targets, joint_ids=right_ids)
            env.scene.write_data_to_sim()
            env.sim.step()
            env.scene.update(env.physics_dt)

            x_position = float(env.robot.data.root_pos_w[0, 0].item())
            print(f"STEP {step:04d}: x={x_position:.4f}" +
                  (f" pose={env.robot.data.root_pos_w[0].tolist()} wheel_vel={env.robot.data.joint_vel[0].tolist()} torque={env.robot.data.applied_torque[0].tolist()}" if step % 30 == 0 else ""), flush=True)
            if x_position >= args.target_x:
                print(f"SUCCESS: robot crossed x={args.target_x:.2f} at step {step}.", flush=True)
                return 0
            if x_position >= progress_x + args.stall_epsilon:
                progress_x, progress_step = x_position, step
            if step - progress_step >= args.stall_window:
                print(
                    f"FAILED: robot stalled near x={x_position:.4f} for {step - progress_step} steps "+
                    f"before x={args.target_x:.2f}.",
                    flush=True,
                )
                return 2
            previous_x = x_position

        print(f"FAILED: timeout at x={previous_x:.4f}; target was x={args.target_x:.2f}.", flush=True)
        return 3
    finally:
        env.close()


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except BaseException:
        import traceback
        traceback.print_exc()
        print('FAILED: diagnostic raised an exception.', flush=True)
    if exit_code:
        os._exit(exit_code)
    app.close()
