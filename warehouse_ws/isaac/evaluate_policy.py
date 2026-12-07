"""Deterministic batch acceptance test for an exported warehouse ONNX policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Load ONNX Runtime before Kit initializes its large native plugin set. Loading
# its pybind DLL afterwards can collide with Kit's runtime libraries on Windows.
import numpy as np
import onnx
import onnxruntime as ort

from isaaclab.app import AppLauncher

try:
    import safety_shield as safety_shield_module
except ModuleNotFoundError:
    # Source-tree fallback.  The Windows deployment copy places this shared
    # module beside the evaluator, while the workspace keeps its canonical
    # copy inside the ROS package that deploys it.
    shared_source_dir = Path(__file__).resolve().parents[1] / "src" / "warehouse_rl" / "warehouse_rl"
    sys.path.insert(0, str(shared_source_dir))
    import safety_shield as safety_shield_module

from safety_shield import LidarSafetyShieldConfig, apply_lidar_safety_shield


parser = argparse.ArgumentParser(description="Evaluate clear-aisle and dynamic-obstacle policy outcomes.")
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--max_steps", type=int, default=900)
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--min_clear_success", type=float, default=0.90)
parser.add_argument("--min_obstacle_success", type=float, default=0.20)
parser.add_argument("--max_collision_rate", type=float, default=0.10)
parser.add_argument("--report", type=Path, default=None)
parser.add_argument(
    "--certification_scope",
    choices=("raw_policy", "onnx_plus_ros_safety_shield"),
    default="raw_policy",
)
parser.add_argument("--shield_stop_distance", type=float, default=0.42)
parser.add_argument("--shield_slow_distance", type=float, default=0.85)
parser.add_argument("--shield_turn_speed", type=float, default=0.65)
parser.add_argument("--shield_robot_radius", type=float, default=0.29)
parser.add_argument("--shield_envelope_margin", type=float, default=0.10)
parser.add_argument("--shield_ttc_threshold", type=float, default=0.80)
parser.add_argument("--shield_min_closing_speed", type=float, default=0.05)
parser.add_argument(
    "--shield_source",
    type=Path,
    default=Path(safety_shield_module.__file__).resolve(),
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    import torch
    from env_cfg import WarehouseNavEnvCfg
    from warehouse_env import WarehouseNavEnv

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    onnx.checker.check_model(onnx.load(str(model_path)))
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    model_input, model_output = session.get_inputs()[0], session.get_outputs()[0]
    if model_input.shape[-1] not in (77, "77") or model_output.shape[-1] not in (2, "2"):
        raise RuntimeError(f"Model contract mismatch: input={model_input.shape}, output={model_output.shape}")

    shield_enabled = args.certification_scope == "onnx_plus_ros_safety_shield"
    shield_config = LidarSafetyShieldConfig(
        stop_distance=args.shield_stop_distance,
        slow_distance=args.shield_slow_distance,
        safety_turn_speed=args.shield_turn_speed,
        robot_radius=args.shield_robot_radius,
        collision_envelope_margin=args.shield_envelope_margin,
        ttc_threshold=args.shield_ttc_threshold,
        min_closing_speed=args.shield_min_closing_speed,
    )
    shield_source = args.shield_source.resolve()
    if shield_enabled and not shield_source.is_file():
        raise FileNotFoundError(f"Missing safety-shield source used for certification: {shield_source}")

    cfg = WarehouseNavEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = WarehouseNavEnv(cfg)
    stages = []
    try:
        for stage_name, probability in (("clear", 0.0), ("dynamic_obstacle", 1.0)):
            env.cfg.obstacle_probability = probability
            observations, _info = env.reset()
            env.episode_length_buf.zero_()
            active = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
            success_count = policy_collision_count = timeout_count = 0
            physical_collision_count = environmental_fault_count = 0
            final_distances = []
            initial_action_mse = None
            initial_policy_action_mean = None
            initial_executed_action_mean = None
            initial_teacher_action_mean = None
            shield_intervention_steps = 0
            shield_hard_stop_steps = 0
            shield_ttc_emergency_steps = 0
            shield_envelope_emergency_steps = 0
            previous_shield_ranges = None
            steps = 0
            for steps in range(1, args.max_steps + 1):
                policy_obs = observations["policy"].detach().cpu().numpy().astype(np.float32)
                actions = session.run(None, {model_input.name: policy_obs})[0]
                if not np.isfinite(actions).all():
                    raise RuntimeError(f"Policy emitted a non-finite action during {stage_name} evaluation.")
                executed_actions = np.clip(actions, -1.0, 1.0).astype(np.float32, copy=True)
                shield_hard_stop_command = np.zeros(args.num_envs, dtype=np.bool_)
                if shield_enabled:
                    lidar_ranges = env._lidar_ranges()[:, :36].detach().cpu().numpy().astype(np.float32)
                    lidar_angles = env._lidar_angles.detach().cpu().numpy().astype(np.float32)
                    active_indices = np.flatnonzero(active.detach().cpu().numpy())
                    for environment_index in active_indices:
                        linear_velocity = (
                            (float(executed_actions[environment_index, 0]) + 1.0)
                            * 0.5
                            * env.cfg.max_linear_speed
                        )
                        angular_velocity = (
                            float(executed_actions[environment_index, 1]) * env.cfg.max_angular_speed
                        )
                        shielded = apply_lidar_safety_shield(
                            linear_velocity,
                            angular_velocity,
                            lidar_ranges[environment_index],
                            lidar_angles,
                            env.cfg.max_linear_speed,
                            shield_config,
                            previous_ranges=(
                                previous_shield_ranges[environment_index]
                                if previous_shield_ranges is not None else None
                            ),
                            delta_time_s=(env.step_dt if previous_shield_ranges is not None else None),
                        )
                        executed_actions[environment_index, 0] = (
                            2.0 * shielded.linear_velocity / env.cfg.max_linear_speed - 1.0
                        )
                        executed_actions[environment_index, 1] = (
                            shielded.angular_velocity / env.cfg.max_angular_speed
                        )
                        shield_intervention_steps += int(shielded.intervened)
                        shield_hard_stop_steps += int(shielded.hard_stopped)
                        shield_ttc_emergency_steps += int(shielded.ttc_emergency)
                        shield_envelope_emergency_steps += int(shielded.envelope_emergency)
                        shield_hard_stop_command[environment_index] = (
                            shielded.hard_stopped
                            and shielded.linear_velocity == 0.0
                            and shielded.angular_velocity == 0.0
                        )
                    previous_shield_ranges = lidar_ranges.copy()
                if steps == 1:
                    teacher_actions = env._teacher_actions().detach().cpu().numpy()
                    initial_action_mse = float(np.square(actions - teacher_actions).mean())
                    initial_policy_action_mean = actions.mean(axis=0).tolist()
                    initial_executed_action_mean = executed_actions.mean(axis=0).tolist()
                    initial_teacher_action_mean = teacher_actions.mean(axis=0).tolist()
                    print(
                        f"{stage_name} initial actions: policy_mean={initial_policy_action_mean}; "
                        f"executed_mean={initial_executed_action_mean}; "
                        f"teacher_mean={initial_teacher_action_mean}; mse={initial_action_mse:.6f}",
                        flush=True,
                    )
                action_tensor = torch.from_numpy(executed_actions).to(env.device)
                observations, _reward, terminated, timed_out, _extras = env.step(action_tensor)
                newly_done = active & (terminated | timed_out)
                if torch.any(newly_done):
                    success_count += int(torch.count_nonzero(newly_done & env._terminal_success).item())
                    physical_collision = newly_done & env._terminal_collision
                    hard_stop_at_impact = torch.from_numpy(shield_hard_stop_command).to(env.device)
                    environmental_fault = physical_collision & hard_stop_at_impact
                    policy_collision = physical_collision & ~hard_stop_at_impact
                    physical_collision_count += int(torch.count_nonzero(physical_collision).item())
                    environmental_fault_count += int(torch.count_nonzero(environmental_fault).item())
                    policy_collision_count += int(torch.count_nonzero(policy_collision).item())
                    timeout_count += int(torch.count_nonzero(newly_done & timed_out).item())
                    # DirectRLEnv can reset completed environments before the
                    # evaluator reads state again.  This buffer is written in
                    # _get_dones before reset, so it remains the actual
                    # terminal distance for this completed episode.
                    final_distances.extend(env._last_terminal_distance[newly_done].detach().cpu().tolist())
                    active[newly_done] = False
                if not torch.any(active):
                    break
            incomplete = int(torch.count_nonzero(active).item())
            timeout_count += incomplete
            denominator = args.num_envs
            stage = {
                "name": stage_name,
                "episodes": denominator,
                "successes": success_count,
                "collisions": policy_collision_count,
                "policy_collisions": policy_collision_count,
                "physical_collisions": physical_collision_count,
                "environmental_faults": environmental_fault_count,
                "timeouts_or_incomplete": timeout_count,
                "success_rate": success_count / denominator,
                "collision_rate": policy_collision_count / denominator,
                "physical_collision_rate": physical_collision_count / denominator,
                "environmental_fault_rate": environmental_fault_count / denominator,
                "mean_final_distance_m": (sum(final_distances) / len(final_distances)
                                           if final_distances else None),
                "control_steps": steps,
                "initial_action_mse": initial_action_mse,
                "initial_policy_action_mean": initial_policy_action_mean,
                "initial_executed_action_mean": initial_executed_action_mean,
                "initial_teacher_action_mean": initial_teacher_action_mean,
                "shield_intervention_steps": shield_intervention_steps,
                "shield_hard_stop_steps": shield_hard_stop_steps,
                "shield_ttc_emergency_steps": shield_ttc_emergency_steps,
                "shield_envelope_emergency_steps": shield_envelope_emergency_steps,
            }
            stages.append(stage)
            print(f"{stage_name}: {stage}", flush=True)
    finally:
        env.close()

    clear, obstacle = stages
    passed = (clear["success_rate"] >= args.min_clear_success and
              obstacle["success_rate"] >= args.min_obstacle_success and
              clear["collision_rate"] <= args.max_collision_rate and
              obstacle["collision_rate"] <= args.max_collision_rate)
    report = {
        "schema_version": 3,
        "status": "PASS" if passed else "FAIL",
        "certification_scope": args.certification_scope,
        "evaluated_at": datetime.now().astimezone().isoformat(),
        "model_sha256": sha256(model_path),
        "observation_size": 77,
        "action_size": 2,
        "seed": args.seed,
        "thresholds": {
            "min_clear_success": args.min_clear_success,
            "min_obstacle_success": args.min_obstacle_success,
            "max_collision_rate": args.max_collision_rate,
        },
        "fault_attribution": {
            "enabled": shield_enabled,
            "environmental_fault_definition": (
                "physical collision while the shared safety shield issued an exact "
                "linear_velocity=0.0 and angular_velocity=0.0 hard-stop command"
            ),
            "collision_gate_metric": "stages[].collision_rate",
            "physical_contacts_retained": True,
        },
        "safety_shield": ({
            "implementation": "safety_shield.apply_lidar_safety_shield",
            "source_path": str(shield_source),
            "source_sha256": sha256(shield_source),
            "parameters": {
                **shield_config.to_dict(),
                "max_linear_speed": cfg.max_linear_speed,
                "max_angular_speed": cfg.max_angular_speed,
            },
        } if shield_enabled else None),
        "stages": stages,
    }
    report_path = (args.report.resolve() if args.report else model_path.with_suffix(".validation.json"))
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['status']}: policy report written to {report_path}", flush=True)
    return 0 if passed else 4


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except BaseException:
        import traceback
        traceback.print_exc()
        print("FAIL: policy evaluation raised an exception", flush=True)
    if exit_code:
        # Kit normalizes process status during graceful shutdown. Preserve a
        # failing validation status for CI/PowerShell; process teardown safely
        # releases the already-closed environment resources.
        os._exit(exit_code)
    app.close()
