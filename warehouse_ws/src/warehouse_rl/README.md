# Warehouse RL inference package

Isaac Lab training is intentionally hosted on Windows at
`C:\\IsaacSim_RL\\warehouse_rl`.  This WSL package is the deployment side: it
loads that Windows-trained ONNX policy and publishes ROS 2 velocity commands.

`warehouse_rl` shares one policy contract across a dependency-light PPO smoke
environment, Isaac Sim scene bootstrap, ONNX export, and ROS 2 inference.

State (41 floats by default): relative goal vector (2), normalized LiDAR bins
(36), current linear/angular velocity (2), and normalized battery level (1).
The policy outputs continuous linear velocity and angular velocity.

## Windows training and export

```bash
cd C:\\IsaacSim_RL\\IsaacLab
C:\\IsaacSim_RL\\isaac_env\\Scripts\\Activate.ps1
.\\isaaclab.bat -p C:\\IsaacSim_RL\\warehouse_rl\\train_ppo.py --headless --num_envs 256 --max_iterations 1500
```

The trainer exports `warehouse_policy.onnx` automatically under its timestamped
Windows run directory. Copy that file into the WSL workspace before inference.

For ROS inference, do not run `warehouse_navigation`'s controller in the same
robot namespace: both intentionally publish `cmd_vel`.

Install `onnxruntime-gpu` into the ROS 2 system Python, rather than only into
Isaac Sim's Windows Python.

```bash
ros2 launch warehouse_rl rl_inference.launch.py robot_count:=1 \
  model_path:=$(pwd)/artifacts/warehouse_policy.onnx
```
