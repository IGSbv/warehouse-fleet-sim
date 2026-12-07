"""Windows-native Isaac Lab / RSL-RL PPO trainer with automatic ONNX export."""

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Train warehouse dynamic-avoidance PPO.")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--max_iterations", type=int, default=1500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--stage",
    choices=("clear", "obstacle", "curriculum", "obstacle_finetune"),
    default="curriculum",
)
parser.add_argument("--resume_checkpoint", type=Path, default=None)
parser.add_argument(
    "--postprocess_only", action="store_true",
    help="Load --resume_checkpoint and run validation/refinement/export without more PPO iterations.",
)
parser.add_argument("--output_dir", type=Path, default=Path(__file__).resolve().parent / "logs")
parser.add_argument("--teacher_pretrain_steps", type=int, default=800)
parser.add_argument(
    "--teacher_refine_steps", type=int, default=250,
    help="Full-actor rollout steps collected per DAgger refinement round.",
)
parser.add_argument("--teacher_refine_rounds", type=int, default=4)
parser.add_argument(
    "--teacher_action_reward_scale",
    type=float,
    default=None,
    help=(
        "Override both nominal and obstacle teacher-imitation reward scales. "
        "Set to 0.0 for pure PPO with no teacher reward."
    ),
)
parser.add_argument("--teacher_learning_rate", type=float, default=1.0e-3)
parser.add_argument("--teacher_pretrain_epochs", type=int, default=25)
parser.add_argument("--teacher_refine_epochs", type=int, default=4)
parser.add_argument(
    "--finetune_learning_rate", type=float, default=5.0e-5,
    help="Fresh PPO learning rate used by checkpoint-based obstacle fine-tuning.",
)
parser.add_argument(
    "--finetune_obstacle_fraction", type=float, default=0.875,
    help="Fraction of DAgger replay blocks containing dynamic obstacles.",
)
parser.add_argument(
    "--finetune_obstacle_probability", type=float, default=0.75,
    help="Moving-obstacle probability for targeted PPO continuation.",
)
parser.add_argument("--min_clear_retention", type=float, default=0.90)
parser.add_argument("--max_clear_collision", type=float, default=0.10)
parser.add_argument(
    "--clear_anchor_weight", type=float, default=8.0,
    help="Relative loss weight for replaying the incumbent on clear routes.",
)
parser.add_argument(
    "--teacher_linear_loss_weight", type=float, default=0.15,
    help="Obstacle-imitation weight for the linear action component.",
)
parser.add_argument(
    "--teacher_angular_loss_weight", type=float, default=1.0,
    help="Obstacle-imitation weight for the steering action component.",
)
parser.add_argument(
    "--steering_only_refinement",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="During obstacle fine-tuning, update only the angular row of the actor output layer.",
)
parser.add_argument("--validation_max_steps", type=int, default=900)
parser.add_argument("--validation_seed", type=int, default=2026)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.postprocess_only and args.resume_checkpoint is None:
    parser.error("--postprocess_only requires --resume_checkpoint")
if args.resume_checkpoint is not None and not args.resume_checkpoint.is_file():
    parser.error(f"Checkpoint not found: {args.resume_checkpoint}")
if args.stage == "obstacle_finetune" and args.resume_checkpoint is None:
    parser.error("--stage obstacle_finetune requires --resume_checkpoint")
if args.num_envs < 1 or args.validation_max_steps < 1:
    parser.error("--num_envs and --validation_max_steps must be positive")
if not args.postprocess_only and args.max_iterations < 1:
    parser.error("--max_iterations must be positive for PPO training")
if not 0.0 <= args.finetune_obstacle_fraction <= 1.0:
    parser.error("--finetune_obstacle_fraction must be within [0, 1]")
if args.teacher_action_reward_scale is not None and args.teacher_action_reward_scale < 0.0:
    parser.error("--teacher_action_reward_scale must be non-negative")
if not 0.0 <= args.finetune_obstacle_probability <= 1.0:
    parser.error("--finetune_obstacle_probability must be within [0, 1]")
if min(args.clear_anchor_weight, args.teacher_linear_loss_weight, args.teacher_angular_loss_weight) <= 0.0:
    parser.error("Replay and action loss weights must be positive")
args.headless = True if not hasattr(args, "headless") else args.headless
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
from rsl_rl.runners import OnPolicyRunner

from env_cfg import WarehouseNavEnvCfg, WarehousePPORunnerCfg
from warehouse_env import WarehouseNavEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _actor_actions(policy, observations) -> torch.Tensor:
    """Run the deployable actor through exactly its training normalizer."""
    actor_observations = policy.get_actor_obs(observations)
    actor_observations = policy.actor_obs_normalizer(actor_observations)
    return policy.actor(actor_observations).clamp(-1.0, 1.0)


@torch.inference_mode()
def evaluate_actor(policy, environment, max_steps: int, seed: int) -> dict:
    """Deterministic held-out clear/dynamic validation for model selection.

    This is intentionally independent from PPO rewards: selection is based on
    terminal task outcomes, the same behavior the ONNX certification checks.
    Reset, lazy simulator buffers and every step must stay in inference mode:
    PPO previously created inference tensors inside the articulation caches.
    This context ends before supervised refinement computes gradients.
    """
    stages = []
    was_training = policy.training
    policy.eval()
    previous_probability = environment.cfg.obstacle_probability
    try:
        for stage_index, (stage_name, probability) in enumerate(
            (("clear", 0.0), ("dynamic_obstacle", 1.0))
        ):
            torch.manual_seed(seed + stage_index)
            environment.cfg.obstacle_probability = probability
            observations, _info = environment.reset()
            active = torch.ones(environment.num_envs, dtype=torch.bool, device=environment.device)
            successes = collisions = timeouts = 0
            terminal_distances = []
            for step in range(1, max_steps + 1):
                actions = _actor_actions(policy, observations)
                observations, _reward, terminated, timed_out, _extras = environment.step(actions)
                newly_done = active & (terminated | timed_out)
                if torch.any(newly_done):
                    successes += int(torch.count_nonzero(newly_done & environment._terminal_success).item())
                    collisions += int(torch.count_nonzero(newly_done & environment._terminal_collision).item())
                    timeouts += int(torch.count_nonzero(newly_done & timed_out).item())
                    terminal_distances.extend(
                        environment._last_terminal_distance[newly_done].detach().cpu().tolist()
                    )
                    active[newly_done] = False
                if not torch.any(active):
                    break
            incomplete = int(torch.count_nonzero(active).item())
            timeouts += incomplete
            stages.append({
                "name": stage_name,
                "episodes": environment.num_envs,
                "successes": successes,
                "collisions": collisions,
                "timeouts_or_incomplete": timeouts,
                "success_rate": successes / environment.num_envs,
                "collision_rate": collisions / environment.num_envs,
                "mean_terminal_distance_m": (
                    sum(terminal_distances) / len(terminal_distances) if terminal_distances else None
                ),
                "control_steps": step,
            })
    finally:
        environment.cfg.obstacle_probability = previous_probability
        policy.train(was_training)
    result = {stage["name"]: stage for stage in stages}
    print(f"Held-out validation: {result}", flush=True)
    return result


def _candidate_improves(
    candidate: dict,
    incumbent: dict,
    min_clear_success: float = 0.90,
    max_clear_collision: float = 0.10,
) -> bool:
    """Accept obstacle gains only while certification-level clear behavior remains."""
    clear_candidate, clear_incumbent = candidate["clear"], incumbent["clear"]
    dynamic_candidate, dynamic_incumbent = candidate["dynamic_obstacle"], incumbent["dynamic_obstacle"]
    preserves_clear = (
        clear_candidate["success_rate"] >= min_clear_success
        and clear_candidate["collision_rate"] <= max_clear_collision
    )
    candidate_score = dynamic_candidate["success_rate"] - dynamic_candidate["collision_rate"]
    incumbent_score = dynamic_incumbent["success_rate"] - dynamic_incumbent["collision_rate"]
    improves_dynamic = candidate_score > incumbent_score + 1.0e-9
    return preserves_clear and improves_dynamic


def distill_teacher(
    runner,
    wrapped_environment,
    environment,
    steps: int,
    stage: str,
    epochs: int,
    actor_fraction: float,
    obstacle_fraction: float = 0.50,
    preserve_clear: bool = False,
) -> float:
    """Supervise from balanced teacher labels on actor-visited states.

    For DAgger refinement actor_fraction is 1.0: the student controls the
    simulator, then the privileged teacher labels the actual recovery states.
    This prevents a low one-step MSE from masking closed-loop drift.
    """
    if steps <= 0:
        return 0.0
    policy = runner.alg.policy
    # RSL-RL advances Isaac inside inference_mode. Keep every subsequent
    # simulator mutation in that mode, then clone observations/labels back to
    # ordinary tensors before autograd touches the actor.
    replay_observations = []
    replay_actions = []
    replay_weights = []
    block_count = 8
    obstacle_blocks = round(block_count * obstacle_fraction)
    block_steps = max(1, (steps + block_count - 1) // block_count)
    observations = None
    policy.train()
    print(
            f"Teacher replay collection stage={stage}; control_steps={steps}; "
            f"obstacle_blocks={obstacle_blocks}/{block_count}; actor_fraction={actor_fraction:.2f}; "
            f"clear_anchor={preserve_clear}",
        flush=True,
    )
    for step in range(1, steps + 1):
        if observations is None or (step - 1) % block_steps == 0:
            block_index = (step - 1) // block_steps
            # Interleave any clear retention blocks instead of grouping them
            # at the end of a long obstacle replay collection.
            obstacle_block = (block_index * obstacle_blocks) % block_count < obstacle_blocks
            environment.cfg.obstacle_probability = 1.0 if obstacle_block else 0.0
            with torch.inference_mode():
                observations, _ = wrapped_environment.reset()
            observations = observations.clone()
        observations = observations.to(environment.device)
        with torch.inference_mode():
            if preserve_clear and not obstacle_block:
                # Optimization starts only after replay collection completes,
                # so the current actor is the exact frozen incumbent here.
                # Storing its outputs avoids deepcopying RSL-RL inference
                # buffers, which PyTorch 2.7 intentionally disallows.
                teacher_actions = _actor_actions(policy, observations)
            else:
                teacher_actions = environment._teacher_actions()
        teacher_actions = teacher_actions.clone()
        with torch.no_grad():
            actor_observations = policy.get_actor_obs(observations)
            actor_observations = policy.actor_obs_normalizer(actor_observations)
            predicted_actions = policy.actor(actor_observations)
        replay_observations.append(actor_observations.detach().clone())
        replay_actions.append(teacher_actions.detach().clone())
        # A smaller clear subset is up-weighted to make retention explicit.
        sample_weight = args.clear_anchor_weight if preserve_clear and not obstacle_block else 1.0
        replay_weights.append(torch.full(
            (actor_observations.shape[0],), sample_weight, device=environment.device
        ))

        with torch.inference_mode():
            rollout_actions = torch.lerp(
                teacher_actions, predicted_actions.clamp(-1.0, 1.0), actor_fraction
            )
            observations, _rewards, _dones, _extras = wrapped_environment.step(rollout_actions)
        observations = observations.clone()

    dataset_observations = torch.cat(replay_observations, dim=0)
    dataset_actions = torch.cat(replay_actions, dim=0)
    dataset_weights = torch.cat(replay_weights, dim=0)
    sample_count = dataset_observations.shape[0]
    permutation = torch.randperm(sample_count, device=environment.device)
    validation_count = max(environment.num_envs, sample_count // 10)
    validation_indices = permutation[:validation_count]
    training_indices = permutation[validation_count:]
    steering_only = preserve_clear and args.steering_only_refinement
    output_layer = None
    if steering_only:
        output_layer = next(
            module for module in reversed(list(policy.actor.modules()))
            if isinstance(module, torch.nn.Linear) and module.out_features == 2
        )
    optimizer = torch.optim.AdamW(
        policy.actor.parameters(),
        lr=args.teacher_learning_rate,
        weight_decay=0.0 if steering_only else 1.0e-5,
    )
    batch_size = min(4096, training_indices.numel())
    validation_loss = float("inf")
    for epoch in range(1, epochs + 1):
        shuffled = training_indices[torch.randperm(training_indices.numel(), device=environment.device)]
        epoch_loss = 0.0
        batches = 0
        for start in range(0, shuffled.numel(), batch_size):
            indices = shuffled[start:start + batch_size]
            prediction = policy.actor(dataset_observations[indices])
            component_loss = torch.nn.functional.smooth_l1_loss(
                prediction, dataset_actions[indices], reduction="none"
            )
            action_weights = torch.tensor(
                (args.teacher_linear_loss_weight, args.teacher_angular_loss_weight),
                dtype=component_loss.dtype,
                device=environment.device,
            )
            element_loss = (component_loss * action_weights).sum(dim=1) / action_weights.sum()
            loss = (element_loss * dataset_weights[indices]).sum() / dataset_weights[indices].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if steering_only:
                # Keep the entire feature extractor and the learned linear
                # velocity output bit-identical to the incumbent.  Only the
                # angular output row receives an obstacle-avoidance update.
                for parameter in policy.actor.parameters():
                    if parameter is not output_layer.weight and parameter is not output_layer.bias:
                        parameter.grad = None
                output_layer.weight.grad[0].zero_()
                output_layer.bias.grad[0].zero_()
            torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().item())
            batches += 1
        with torch.no_grad():
            validation_loss = float(torch.nn.functional.smooth_l1_loss(
                policy.actor(dataset_observations[validation_indices]),
                dataset_actions[validation_indices],
            ).item())
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Teacher distillation {stage}: epoch={epoch}/{epochs}; "
                f"train_loss={epoch_loss / max(1, batches):.6f}; "
                f"validation_loss={validation_loss:.6f}; samples={sample_count}",
                flush=True,
            )
    return validation_loss


def main():
    torch.manual_seed(args.seed)
    env_cfg = WarehouseNavEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.obstacle_probability = 0.0 if args.stage in ("clear", "curriculum") else 1.0
    if args.teacher_action_reward_scale is not None:
        # One CLI switch controls both branches so 0.0 is a complete teacher
        # reward shutdown, including obstacle-heavy episodes.
        env_cfg.teacher_action_reward_scale = args.teacher_action_reward_scale
        env_cfg.teacher_obstacle_action_reward_scale = args.teacher_action_reward_scale
    environment = WarehouseNavEnv(env_cfg)
    try:
        wrapped_environment = RslRlVecEnvWrapper(environment, clip_actions=1.0)
        agent_cfg = WarehousePPORunnerCfg()
        agent_cfg.max_iterations = args.max_iterations
        agent_cfg.seed = args.seed
        if args.stage == "obstacle_finetune":
            # Continue from useful navigation features with conservative
            # updates.  Loading a 1,500-iteration adaptive optimizer would
            # also restore stale momentum and a decayed learning rate.
            agent_cfg.algorithm.learning_rate = args.finetune_learning_rate
        run_dir = args.output_dir / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir.mkdir(parents=True, exist_ok=False)
        source_dir = run_dir / "source_snapshot"
        source_dir.mkdir()
        for name in ("robot_cfg.py", "env_cfg.py", "warehouse_env.py", "train_ppo.py", "export_checkpoint_to_onnx.py"):
            shutil.copy2(Path(__file__).with_name(name), source_dir / name)
        runner = OnPolicyRunner(
            wrapped_environment, agent_cfg.to_dict(), log_dir=str(run_dir), device=environment.device
        )
        pretrain_loss = None
        resumed_checkpoint_hash = None
        resumed_iteration = None
        baseline_validation = None
        best_validation = None
        best_policy_state = None
        best_optimizer_state = None
        selection_history = []
        if args.resume_checkpoint is not None:
            checkpoint = args.resume_checkpoint.resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            load_optimizer = args.stage != "obstacle_finetune"
            runner.load(str(checkpoint), load_optimizer=load_optimizer, map_location=environment.device)
            resumed_iteration = runner.current_learning_iteration
            resumed_checkpoint_hash = sha256(checkpoint)
            print(
                f"Resumed policy from {checkpoint}; optimizer={'restored' if load_optimizer else 'fresh'}",
                flush=True,
            )
            if args.stage == "obstacle_finetune" and not args.postprocess_only:
                # A saved iteration N has already completed.  Continue at N+1
                # rather than training iteration N twice.
                runner.current_learning_iteration += 1
                baseline_validation = evaluate_actor(
                    runner.alg.policy, environment, args.validation_max_steps, args.validation_seed
                )
                best_validation = baseline_validation
                best_policy_state = copy.deepcopy(runner.alg.policy.state_dict())
                best_optimizer_state = copy.deepcopy(runner.alg.optimizer.state_dict())
                selection_history.append({
                    "candidate": "resume_baseline",
                    "accepted": True,
                    "validation": baseline_validation,
                })
        else:
            pretrain_loss = distill_teacher(
                runner,
                wrapped_environment,
                environment,
                args.teacher_pretrain_steps,
                "pretrain",
                args.teacher_pretrain_epochs,
                actor_fraction=0.0,
            )
        if args.postprocess_only:
            # RSL-RL normally initializes logger_type inside learn().  Recovery
            # skips learn(), but save() still requires this logging setup.
            runner._prepare_logging_writer()
            print(
                f"Postprocessing saved iteration {runner.current_learning_iteration} in {run_dir}; "
                "skipping PPO and teacher pretraining.", flush=True,
            )
            phases = ()
        elif args.stage == "curriculum":
            if args.max_iterations < 3:
                phases = (("clear", 0.0, args.max_iterations),)
            else:
                clear_steps = max(1, round(args.max_iterations * 0.30))
                mixed_steps = max(1, round(args.max_iterations * 0.30))
                robust_steps = args.max_iterations - clear_steps - mixed_steps
                if robust_steps < 1:
                    clear_steps -= 1 - robust_steps
                    robust_steps = 1
                phases = (("clear", 0.0, clear_steps), ("mixed", 0.35, mixed_steps),
                          ("robust", 0.75, robust_steps))
        elif args.stage == "obstacle_finetune":
            # A single fixed-probability phase makes the targeted continuation
            # reproducible and ensures 25% of episodes remain clear anchors at
            # the recommended 0.75 setting.
            phases = ((
                "temporal_obstacle_adaptation",
                args.finetune_obstacle_probability,
                args.max_iterations,
            ),)
        else:
            phases = ((args.stage, env_cfg.obstacle_probability, args.max_iterations),)
        for index, (phase, probability, iterations) in enumerate(phases):
            environment.cfg.obstacle_probability = probability
            with torch.inference_mode():
                wrapped_environment.reset()
            print(f"Curriculum phase={phase}; obstacle_probability={probability:.2f}; iterations={iterations}", flush=True)
            runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=index == 0)
            if args.stage == "obstacle_finetune":
                candidate_validation = evaluate_actor(
                    runner.alg.policy, environment, args.validation_max_steps, args.validation_seed
                )
                accepted = _candidate_improves(
                    candidate_validation,
                    best_validation,
                    args.min_clear_retention,
                    args.max_clear_collision,
                )
                selection_history.append({
                    "candidate": f"ppo_{phase}",
                    "accepted": accepted,
                    "validation": candidate_validation,
                })
                if accepted:
                    best_validation = candidate_validation
                    best_policy_state = copy.deepcopy(runner.alg.policy.state_dict())
                    best_optimizer_state = copy.deepcopy(runner.alg.optimizer.state_dict())
                    print(f"Accepted {phase} as the new obstacle-fine-tune incumbent.", flush=True)
                else:
                    runner.alg.policy.load_state_dict(best_policy_state)
                    runner.alg.optimizer.load_state_dict(best_optimizer_state)
                    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
                    print(
                        f"Rejected {phase}; restored the last policy that retained clear navigation.",
                        flush=True,
                    )
            # RSL-RL leaves this counter on the index it just completed.  Move
            # to the next index before another learn() call so curriculum
            # phases neither repeat nor overwrite a boundary checkpoint.
            if index < len(phases) - 1:
                runner.current_learning_iteration += 1

        # Preserve the unmodified PPO actor.  It is a legitimate candidate and
        # must never be overwritten by a later supervised refinement pass.
        ppo_checkpoint_path = run_dir / f"ppo_model_{runner.current_learning_iteration}.pt"
        runner.save(str(ppo_checkpoint_path))
        if best_validation is None:
            best_validation = evaluate_actor(
                runner.alg.policy, environment, args.validation_max_steps, args.validation_seed
            )
            best_policy_state = copy.deepcopy(runner.alg.policy.state_dict())
            selection_history = [{
                "candidate": "ppo_final",
                "accepted": True,
                "validation": best_validation,
            }]
        refine_losses = []
        for refinement_round in range(1, args.teacher_refine_rounds + 1):
            actor_fraction = (
                min(1.0, 0.50 + 0.20 * (refinement_round - 1))
                if args.stage == "obstacle_finetune" else 1.0
            )
            refinement_loss = distill_teacher(
                runner,
                wrapped_environment,
                environment,
                args.teacher_refine_steps,
                f"dagger_round_{refinement_round}",
                args.teacher_refine_epochs,
                actor_fraction=actor_fraction,
                obstacle_fraction=(
                    args.finetune_obstacle_fraction
                    if args.stage == "obstacle_finetune" else 0.50
                ),
                preserve_clear=args.stage == "obstacle_finetune",
            )
            refine_losses.append(refinement_loss)
            candidate_validation = evaluate_actor(
                runner.alg.policy, environment, args.validation_max_steps, args.validation_seed
            )
            accepted = _candidate_improves(
                candidate_validation,
                best_validation,
                args.min_clear_retention,
                args.max_clear_collision,
            )
            selection_history.append({
                "candidate": f"dagger_round_{refinement_round}",
                "accepted": accepted,
                "validation": candidate_validation,
                "teacher_validation_loss": refinement_loss,
            })
            if accepted:
                best_validation = candidate_validation
                best_policy_state = copy.deepcopy(runner.alg.policy.state_dict())
                print(f"Accepted DAgger refinement round {refinement_round} as the new best actor.", flush=True)
            else:
                # A low supervised loss is insufficient if rollout outcomes
                # regress.  Roll back before collecting the next DAgger set.
                runner.alg.policy.load_state_dict(best_policy_state)
                print(
                    f"Rejected DAgger refinement round {refinement_round}; restored the best validated actor.",
                    flush=True,
                )

        runner.alg.policy.load_state_dict(best_policy_state)
        print("PPO and DAgger selection completed; exporting the best validated actor to ONNX.", flush=True)
        checkpoint_path = run_dir / "best_policy.pt"
        runner.save(str(checkpoint_path))
        export_dir = run_dir / "exported"
        onnx_path = export_dir / "warehouse_policy.onnx"
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("export_checkpoint_to_onnx.py")),
            "--checkpoint", str(checkpoint_path), "--output", str(onnx_path),
        ], check=True)
        manifest = {
            "schema_version": 1,
            "created_at": datetime.now().astimezone().isoformat(),
            "stage": args.stage,
            "seed": args.seed,
            "num_envs": args.num_envs,
            "mode": "postprocess_only" if args.postprocess_only else "train",
            "requested_iterations": 0 if args.postprocess_only else args.max_iterations,
            "ppo_iterations_this_run": sum(phase[2] for phase in phases),
            "resume_checkpoint": str(args.resume_checkpoint.resolve()) if args.resume_checkpoint else None,
            "resume_checkpoint_sha256": resumed_checkpoint_hash,
            "resume_iteration": resumed_iteration,
            "baseline_validation": baseline_validation,
            "final_runner_iteration": runner.current_learning_iteration,
            "teacher_pretrain_steps": 0 if args.resume_checkpoint is not None else args.teacher_pretrain_steps,
            "teacher_refine_steps_per_round": args.teacher_refine_steps,
            "teacher_refine_rounds": args.teacher_refine_rounds,
            "teacher_reward_scales": {
                "nominal": env_cfg.teacher_action_reward_scale,
                "obstacle": env_cfg.teacher_obstacle_action_reward_scale,
            },
            "teacher_pretrain_epochs": args.teacher_pretrain_epochs,
            "teacher_refine_epochs": args.teacher_refine_epochs,
            "finetune_learning_rate": (
                args.finetune_learning_rate if args.stage == "obstacle_finetune" else None
            ),
            "finetune_obstacle_fraction": (
                args.finetune_obstacle_fraction if args.stage == "obstacle_finetune" else None
            ),
            "finetune_obstacle_probability": (
                args.finetune_obstacle_probability if args.stage == "obstacle_finetune" else None
            ),
            "clear_retention_floor": args.min_clear_retention,
            "clear_anchor_weight": args.clear_anchor_weight,
            "teacher_action_loss_weights": [
                args.teacher_linear_loss_weight,
                args.teacher_angular_loss_weight,
            ],
            "steering_only_refinement": args.steering_only_refinement,
            "teacher_pretrain_mean_loss": None if args.resume_checkpoint is not None else pretrain_loss,
            "teacher_refine_mean_losses": refine_losses,
            "selected_validation": best_validation,
            "observation_size": env_cfg.observation_space,
            "action_size": 2,
            "action_encoding": "normalized_linear_angular",
            "checkpoint": checkpoint_path.name,
            "ppo_checkpoint": ppo_checkpoint_path.name,
            "checkpoint_sha256": sha256(checkpoint_path),
            "model_sha256": sha256(onnx_path),
            "robot_usd_sha256": sha256(Path(__file__).with_name("assets") / "warehouse_bot.usd"),
            "scene_usd_sha256": sha256(Path(__file__).with_name("assets") / "warehouse_scene.usd"),
        }
        (export_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (export_dir / "training_selection.json").write_text(
            json.dumps({
                "schema_version": 1,
                "validation_seed": args.validation_seed,
                "validation_max_steps": args.validation_max_steps,
                "selection_history": selection_history,
                "selected_validation": best_validation,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        return onnx_path
    finally:
        environment.close()


if __name__ == "__main__":
    exit_code = 1
    try:
        exported_model = main()
        print(f"Training/export complete: {exported_model}", flush=True)
        exit_code = 0
    except BaseException:
        import traceback
        traceback.print_exc()
    if exit_code:
        os._exit(exit_code)
    simulation_app.close()
