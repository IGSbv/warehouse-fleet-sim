# Operations Runbook

## 1. Build and test ROS packages

```bash
cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
PYTHONNOUSERSITE=1 colcon build --symlink-install
source install/setup.bash
python3 -m pytest -q \
  src/warehouse_fleet_manager/test \
  src/warehouse_navigation/test \
  src/warehouse_rl/test
```

WSL may print a harmless sub-second `Clock skew detected` warning for build
files on `/mnt/c`. A nonzero colcon status or missing generated interface is not
harmless and must block launch.

## 2. Run the complete stack

Classical controller, one terminal:

```bash
ros2 launch warehouse_gazebo system.launch.py \
  robot_count:=5 controller:=classical gui:=true
```

RL controller, only after policy evaluation passes:

```bash
ros2 launch warehouse_gazebo system.launch.py \
  robot_count:=1 controller:=rl gui:=true provider:=cpu \
  model_path:=/mnt/c/IsaacSim_RL/warehouse_rl/logs/<run>/exported/warehouse_policy.onnx
```

The combined launch never starts classical and learned controllers in the same
namespace, preventing multiple publishers from competing on `cmd_vel`.

## 3. Submit a task

```bash
ros2 service call /fleet/assign_task warehouse_interfaces/srv/AssignTask \
"{task: {task_id: order_001, pickup_pose: {header: {frame_id: robot_1/odom}, pose: {position: {x: -4.0, y: -4.5}, orientation: {w: 1.0}}}, dropoff_pose: {header: {frame_id: robot_1/odom}, pose: {position: {x: 3.0, y: -4.5}, orientation: {w: 1.0}}}, priority: 80, status: 0}, robot_id: robot_1}"
```

Monitor the explicit terminal result and the returned idle state:

```bash
ros2 topic echo /robot_1/task_result --once
ros2 topic echo /robot_1/status --once
```

## 4. Rebuild Isaac assets

The automated path is authoritative and applies per-collider PhysX materials:

```powershell
cd C:\Users\SBV\Documents\ChatGPT\aiml\warehouse_ws
.\tools\sync_isaac_project.ps1 -RebuildAssets
```

This expands Xacro, validates the URDF, imports the robot, binds high-friction
tire and low-friction caster materials, generates scene USD, and verifies all
245 authored bounds. It replaces the error-prone manual importer workflow.

## 5. Train, evaluate, deploy

```powershell
cd C:\IsaacSim_RL\IsaacLab
.\isaaclab.bat -p C:\IsaacSim_RL\warehouse_rl\train_ppo.py `
  --headless --num_envs 256 --max_iterations 1500 --stage curriculum
```

Training snapshots its source, saves checkpoints, checks ONNX structure, and
writes `run_manifest.json` with hashes. Evaluation is a separate mandatory gate:

```powershell
.\isaaclab.bat -p C:\IsaacSim_RL\warehouse_rl\evaluate_policy.py `
  --headless --num_envs 32 `
  --model C:\IsaacSim_RL\warehouse_rl\logs\<run>\exported\warehouse_policy.onnx
```

Default pass criteria are at least 90% clear-route success, at least 75%
dynamic-obstacle success, and no more than 10% collisions in either stage.
Failed reports are retained but the ROS inference node refuses them.

### Recover after PPO finishes but validation/refinement/export fails

Use the preserved `ppo_model_1499.pt` from the completed 1,500-iteration run.
The recovery mode runs no PPO iterations and skips teacher pretraining. It
creates a new timestamped directory, preserving the source checkpoint and its
hash in the new manifest:

```powershell
& C:\IsaacSim_RL\isaac_env\Scripts\Activate.ps1
Set-Location C:\IsaacSim_RL\IsaacLab
.\isaaclab.bat -p C:\IsaacSim_RL\warehouse_rl\train_ppo.py `
  --headless --num_envs 256 --postprocess_only `
  --resume_checkpoint C:\IsaacSim_RL\warehouse_rl\logs\2026-09-14_13-34-06\ppo_model_1499.pt `
  --output_dir C:\IsaacSim_RL\warehouse_rl\recovery_logs
```

Validation keeps simulator resets and steps inside `torch.inference_mode()`;
refinement leaves that context before computing gradients. The actor receives
the observation-group dictionary expected by RSL-RL. A recovery run also
initializes the runner's checkpoint logging without calling `learn()`.

Inspect `exported/run_manifest.json` for `ppo_iterations_this_run: 0`,
`final_runner_iteration: 1499`, and the source checkpoint hash. The selected
ONNX is written to `exported/warehouse_policy.onnx`. A successful export is
not a certification pass; run the independent evaluation gate on that file.

## 6. Full deterministic acceptance

```powershell
cd C:\Users\SBV\Documents\ChatGPT\aiml\warehouse_ws
.\tools\run_acceptance.ps1
```

This rebuilds assets, runs unit tests and the Gazebo mission, then runs both
Isaac physical-wheel diagnostics. Policy evaluation remains separate because it
depends on the selected checkpoint.
