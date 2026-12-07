# Verification Record

Recorded on 2026-09-13 on an RTX 4060 Laptop GPU, Windows 11, WSL2 Ubuntu 22.04,
ROS 2 Humble, Gazebo Classic 11.10.2, Isaac Sim 5.1, and Isaac Lab 2.3.2 source.

| Gate | Observed result |
|---|---|
| Environment audit | 26 PASS, 1 Isaac-runtime warning, 0 FAIL |
| Warehouse SDF parser | `Check complete` |
| URDF parser | Complete link tree parsed successfully |
| Scene USD bounds | 245/245 components verified; floor top at z=0 |
| Isaac wheel diagnostic | Crossed x=-1.00 from x=-3.50 in 231 physics steps |
| Isaac closed-loop diagnostic | Goal termination at control step 228 |
| PPO pipeline smoke | 8 environments, 2 iterations, checkpoint and ONNX exported |
| ROS Python tests | 9 passed |
| Gazebo LiDAR | 12.0 m configured maximum observed |
| Gazebo wheel motion | x=-5.00 to x=-3.60 under forward command |
| End-to-end task | `integration_001` succeeded; robot returned to IDLE |
| End pose | approximately (1.98, -4.38) for requested (2.0, -4.5) |

## Defects closed by these gates

The original Isaac scene authored scale before translation. USD therefore
scaled translations: a perimeter wall intended for x≈-7 appeared around x=-1,
and the floor surface appeared at z=0.045. The generator now authors translation
before scale and rejects any bound mismatch.

The first physical robot export also had insufficiently controlled contact
materials. The importer now expands editable geometry, binds separate tire,
caster, and chassis PhysX materials, sets 5 mm contact offsets, and disables
self-collision at the articulation. The passing wheel diagnostic uses joint
targets only; it never writes root velocity.

## Release rule

The deterministic gates prove asset consistency and control plumbing. They do
not prove a learned policy. A policy is deployable only when its own batch
evaluation writes a matching SHA-256 `PASS` report next to the ONNX file.

## 2026-09-14: Post-PPO crash recovery

Corrected validation to keep reset/step operations inside inference mode and
to pass RSL-RL the observation-group dictionary. Added `--postprocess_only`
with checkpoint-logger initialization to resume validation/refinement/export.
Two CPU regressions cover inference-buffer mutation, observation groups,
repeated evaluation, exception cleanup, and subsequent autograd.

The actual recovery completed from
`C:\IsaacSim_RL\warehouse_rl\logs\2026-09-14_13-34-06\ppo_model_1499.pt`
into `C:\IsaacSim_RL\warehouse_rl\recovery_logs\2026-09-14_14-05-59`.
The manifest records zero additional PPO iterations and final iteration 1499.
Original checkpoint SHA-256 remained
`233d8bf86443d7d3c108eaace5528644d5525e78efd73692541cc7ee0ea3a69d`.

All four refinement candidates regressed clear-route success and were rejected.
Selected checkpoint weights exactly match the preserved PPO checkpoint.
Internal selection validation (256 episodes per stage) measured:

| Stage | Successes | Collisions | Timeouts |
|---|---:|---:|---:|
| Clear | 256/256 | 0/256 | 0/256 |
| Dynamic obstacle | 48/256 | 208/256 | 0/256 |

Exported ONNX SHA-256:
`b79b600a459af9f1c24a2ac6ff3d1f6a2f1d1bf4f33420f89d1a61bd7c1ff3a1`.
ONNX/PyTorch parity passed on a batch of 16 inputs (maximum absolute error
1.91e-6). This verifies recovery and export, not collision-avoidance capability.
No independent certification PASS has been issued for this model.

## 2026-09-15: Static RL certification and Gazebo acceptance

The selected 77-observation ONNX policy was evaluated as the composed ONNX
controller plus ROS safety shield. Raw Gazebo LiDAR produced repeated false TTC
events, so the deployment was explicitly certified for static warehouse
obstacles with TTC disabled. The 0.42 m frontal stop, continuous slowdown, and
0.39 m footprint envelope remain enabled.

| Gate | Observed result |
|---|---|
| Certificate status | `PASS` |
| Certification scope | `onnx_plus_static_ros_safety_shield` |
| Gating stages | `clear` only |
| Clear-route success | 249/256 (97.27%) |
| Clear-route collisions | 0/256 (0%) |
| Model SHA-256 | `39044323625f71c3246bf80c40b1f9e4ad6e670704a4169f9e8697632b108e2c` |
| Shield SHA-256 | `abfab40218f6d3c977ffecda9ec62907d3f65aa1cc99adf55274d8f53e1e208c` |
| ROS shield tests | 10 passed |
| Gazebo RL acceptance | pickup, drop-off, task result, and IDLE recovery passed |

The evaluator still records dynamic-obstacle diagnostics, but they are
non-gating and must not be presented as a dynamic-obstacle certification.

## 2026-12-07: Dynamic-obstacle Gazebo tests

`tools/run_dynamic_obstacle_tests.sh`: a blind 0.25 m-radius pedestrian walks
through the robots' routes while real delivery tasks run. `PASS` requires no
robot-caused or robot-robot contact and every task succeeded (a blind
pedestrian walking into a stopped robot is recorded as `obstacle_hit` and
does not fail the run).

| Controller | Scenario | Before (`20261207_204157`) | After (`20261207_233213`) |
|---|---|---|---|
| RL | crossing | FAIL_TASK, 0/1, obstacle_hit 2 | PASS, 1/1, obstacle_hit 2 |
| RL | headon | FAIL_TASK, 0/1 (shield stall at rack) | PASS, 1/1 at 219.9 s of 220 s (marginal; an earlier run timed out) |
| RL | fleet | FAIL_COLLISION, 0/5, robot_caused 1, obstacle_hit 55, robot_robot 9 | FAIL_TASK, 0/5, no contacts |
| Classical | crossing | FAIL_COLLISION, 1/1, robot_caused 1 | PASS, 1/1, no contacts |
| Classical | headon | PASS, 1/1 | PASS, 1/1 |
| Classical | fleet | FAIL_COLLISION, 0/5, robot_robot 15 | PASS, 5/5 in 131 s, no contacts |

Static regression after the change: 26 ROS package tests passed (the 16
original plus 10 dynamic-guard/planner tests); `run_gazebo_acceptance.sh`
passed for both classical and RL. The certified shield source hash is
unchanged (`abfab402...e208c`), so the static RL certificate still verifies.

Remaining RL limits (need retraining, not deployment changes): the policy
cruises at 0.1-0.27 m/s, brakes and turns away whenever it faces a rack face
within ~1.5 m, ignores goals behind it, and steers with a ~16 degree left-goal
bias. In the fleet scenario the robots leave the bay row towards a rack face
and cannot finish five ~40 m deliveries within 320 s.
