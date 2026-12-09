# Warehouse Autonomous Mobile Robot Simulation

An end-to-end ROS 2 warehouse robotics project with:

- Gazebo Classic warehouse simulation
- one to twenty namespaced differential-drive robots
- 360-degree LiDAR and odometry
- Hungarian fleet task allocation
- A* global path planning and traffic coordination
- classical or ONNX reinforcement-learning control
- a deterministic ROS safety shield and validation gate

The easiest way to demonstrate the project on another computer is the
**classical controller**. The RL controller additionally requires the trained
ONNX model and its matching validation JSON file.

## Current verified status

The following configuration was tested successfully on Windows 11, WSL2,
Ubuntu 22.04, ROS 2 Humble, and Gazebo Classic 11:

- five-robot classical simulation: working
- Hungarian allocation and A* navigation: working
- one-robot RL Gazebo acceptance: working
- certified static RL clear-route success: 97.27%
- certified static RL collision rate: 0%
- dynamic-obstacle Gazebo tests (moving pedestrian): classical crossing,
  head-on and five-robot fleet pass; RL crossing and head-on pass (head-on
  only just within its time limit); RL fleet still fails on time. See
  `docs/VERIFICATION.md` and run `bash tools/run_dynamic_obstacle_tests.sh`.
- realistic five-robot floor (people, AGVs, clutter), classical controller:
  299/300 jobs, 0 robot-caused contacts, 95% lower bound 98.4%, one seed.
  Limits and the dynamic-test results are in `docs/RESULTS.md`.

The deployed RL certificate is intentionally scoped to **static warehouse
obstacles only**. Temporal TTC is disabled because raw Gazebo LiDAR produced
false emergency braking. The 0.42 m frontal stop and 0.39 m circular footprint
envelope remain active. Do not represent this policy as dynamically certified.

## System layout

```text
Windows 11
├── WSL2 Ubuntu 22.04
│   └── ROS 2 Humble + Gazebo Classic + warehouse_ws
└── Optional Windows-native training environment
    └── Isaac Sim 5.1 + Isaac Lab + CUDA
```

Isaac Sim is not required to run an already trained policy in Gazebo. It is
only required to rebuild USD assets, train policies, or regenerate a
certification report.

## 1. Run on this computer

Open an Ubuntu/WSL terminal.

### Build the workspace

```bash
cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws
source /opt/ros/humble/setup.bash
unset PYTHONNOUSERSITE
rosdep install --from-paths src --ignore-src -r -y
PYTHONNOUSERSITE=1 colcon build --symlink-install
source install/setup.bash
```

Re-run the two `source` commands in every newly opened WSL terminal:

```bash
source /opt/ros/humble/setup.bash
source /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws/install/setup.bash
```

### Option A: five robots with the classical controller

```bash
cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch warehouse_gazebo system.launch.py \
  robot_count:=5 controller:=classical gui:=true
```

Gazebo should open with five robots at the dispatch area. Keep this terminal
running.

### Option B: one robot with the certified RL controller

```bash
cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws
source /opt/ros/humble/setup.bash
unset PYTHONNOUSERSITE
source install/setup.bash

MODEL=/mnt/c/IsaacSim_RL/warehouse_rl/logs/2026-09-14_18-53-03/exported/warehouse_policy.onnx

ros2 launch warehouse_gazebo system.launch.py \
  robot_count:=1 controller:=rl gui:=true provider:=cpu \
  model_path:="$MODEL"
```

The following two files must remain next to each other and must not be renamed
independently:

```text
warehouse_policy.onnx
warehouse_policy.validation.json
```

The node verifies the model SHA-256, validation status, observation/action
shape, certification scope, safety-shield source hash, and shield parameters
before publishing motion commands.

### Submit a pickup/drop-off task

Open a second WSL terminal while the simulator is running:

```bash
cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 service call /fleet/assign_task warehouse_interfaces/srv/AssignTask \
"{task: {task_id: demo_001, pickup_pose: {header: {frame_id: robot_1/odom}, pose: {position: {x: -4.0, y: -4.5}, orientation: {w: 1.0}}}, dropoff_pose: {header: {frame_id: robot_1/odom}, pose: {position: {x: -3.0, y: -4.5}, orientation: {w: 1.0}}}, priority: 100, status: 0}, robot_id: robot_1}"
```

Monitor the mission:

```bash
ros2 topic echo /robot_1/status
ros2 topic echo /robot_1/cmd_vel
ros2 topic echo /robot_1/task_result --once
```

Stop the launch with `Ctrl+C` in its original terminal.

### Run the automated acceptance test

Do not start another copy of the stack manually. The script creates an isolated
ROS domain and Gazebo master, launches the stack headlessly, sends a task,
checks physical motion and IDLE recovery, and shuts down its own processes.

Classical:

```bash
cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws
./tools/run_gazebo_acceptance.sh
```

RL:

```bash
cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws
MODEL=/mnt/c/IsaacSim_RL/warehouse_rl/logs/2026-09-14_18-53-03/exported/warehouse_policy.onnx
CONTROLLER=rl MODEL_PATH="$MODEL" PROVIDER=cpu GUI=false \
  ./tools/run_gazebo_acceptance.sh
```

A successful run ends with:

```text
SUCCESS: Gazebo rl control, LiDAR, assignment, physical motion, task result, and IDLE recovery passed.
```

## 2. Prepare a friend's computer

### Hardware and operating-system requirements

Minimum recommended configuration:

- Windows 10/11 with WSL2 support
- Ubuntu 22.04 WSL distribution
- 8 GB RAM; 16 GB recommended for five robots
- approximately 15 GB free disk space
- a GPU is optional for Gazebo and ONNX CPU inference
- NVIDIA GPU and the separate Isaac installation are only needed for training

### Install WSL2

In an Administrator PowerShell terminal:

```powershell
wsl --install -d Ubuntu-22.04
wsl --update
```

Restart Windows if requested, open Ubuntu, and create the Linux username and
password. If Ubuntu is already installed, verify WSL2 with:

```powershell
wsl --list --verbose
```

### Install ROS 2 Humble and Gazebo dependencies

Install ROS 2 Humble using the official Ubuntu Debian-package instructions:

<https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html>

Then run inside Ubuntu/WSL:

```bash
sudo apt update
sudo apt install -y \
  ros-humble-desktop \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-rmw-cyclonedds-cpp \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-vcstool \
  python3-pip \
  python3-pytest

sudo rosdep init 2>/dev/null || true
rosdep update
```

Gazebo Classic is end-of-life, but this project retains it for compatibility
with ROS 2 Humble. Do not substitute modern `gz sim` for the `gazebo`/
`gzserver` commands used by this workspace.

### Copy the project

Share the `warehouse_ws` folder using Git, a ZIP archive, or an external drive.
Do **not** copy the generated `build`, `install`, or `log` directories; the
friend should build these locally.

Recommended archive contents:

```text
warehouse_ws/
├── src/
├── tools/
├── docs/
├── isaac/                 # optional unless training/evaluation is required
└── README.md
```

For RL operation, also share both certified artifacts:

```text
warehouse_policy.onnx
warehouse_policy.validation.json
```

Place the project in the friend's Ubuntu home directory for better build
performance. From WSL, assuming the ZIP was extracted on the Windows Desktop:

```bash
cp -a /mnt/c/Users/<WINDOWS_USERNAME>/Desktop/warehouse_ws ~/warehouse_ws
cd ~/warehouse_ws
rm -rf build install log
```

Replace `<WINDOWS_USERNAME>` with the friend's Windows account folder name.

### Build on the friend's computer

```bash
cd ~/warehouse_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
PYTHONNOUSERSITE=1 colcon build --symlink-install
unset PYTHONNOUSERSITE
source install/setup.bash
```

Test the ROS packages:

```bash
python3 -m pytest -q \
  src/warehouse_fleet_manager/test \
  src/warehouse_navigation/test \
  src/warehouse_rl/test
```

### Run the classical simulation on the friend's computer

```bash
cd ~/warehouse_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch warehouse_gazebo system.launch.py \
  robot_count:=5 controller:=classical gui:=true
```

No trained model or Isaac Sim installation is required for this mode.

### Run RL simulation on the friend's computer

Install CPU ONNX Runtime in WSL:

```bash
python3 -m pip install --user onnxruntime
unset PYTHONNOUSERSITE
```

Copy the ONNX and validation JSON into a directory such as:

```text
~/warehouse_ws/models/warehouse_policy.onnx
~/warehouse_ws/models/warehouse_policy.validation.json
```

The validation report contains the hash of the shared safety-shield source.
Therefore the friend must use the same project revision that produced the
certificate. Changing `safety_shield.py`, changing the ONNX file, or separating
the files causes a deliberate fail-closed startup.

Launch:

```bash
cd ~/warehouse_ws
source /opt/ros/humble/setup.bash
unset PYTHONNOUSERSITE
source install/setup.bash

MODEL="$HOME/warehouse_ws/models/warehouse_policy.onnx"
ros2 launch warehouse_gazebo system.launch.py \
  robot_count:=1 controller:=rl gui:=true provider:=cpu \
  model_path:="$MODEL"
```

Run the portable acceptance test:

```bash
CONTROLLER=rl MODEL_PATH="$MODEL" PROVIDER=cpu GUI=false \
  ./tools/run_gazebo_acceptance.sh
```

The script determines the workspace from its own location, so it works under a
different Windows or Linux username.

## 3. Troubleshooting

### `Package 'warehouse_...' not found`

The workspace was not sourced in the current terminal:

```bash
source /opt/ros/humble/setup.bash
source <workspace>/install/setup.bash
```

### `The message type ... is invalid`

Rebuild the interfaces and source the resulting workspace:

```bash
cd <workspace>
source /opt/ros/humble/setup.bash
PYTHONNOUSERSITE=1 colcon build --symlink-install
unset PYTHONNOUSERSITE
source install/setup.bash
```

### `Missing policy validation report` or hash mismatch

Confirm that these files are adjacent and share the same base name:

```text
warehouse_policy.onnx
warehouse_policy.validation.json
```

Do not edit either file. Also confirm the project revision contains the exact
certified `warehouse_rl/safety_shield.py`.

### Gazebo opens but robots do not move

Check that a task was accepted and that only one controller publishes to the
robot namespace:

```bash
ros2 topic info /robot_1/cmd_vel -v
ros2 topic echo /robot_1/assigned_task --once
ros2 topic echo /robot_1/scan --once
ros2 topic echo /robot_1/odom --once
```

Do not launch `navigation_stack.launch.py` separately when `system.launch.py`
is already running.

### Gazebo master or entity conflicts

Stop older launch terminals with `Ctrl+C`. For automated verification, use
`run_gazebo_acceptance.sh`; it allocates an isolated ROS domain and Gazebo
master port automatically.

### Gazebo GUI problems in WSL

Windows 11 normally displays Linux GUI applications through WSLg. Verify WSL is
updated with `wsl --update`. For a headless test, use `GUI=false` with the
acceptance script.

## 4. Project documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Operations runbook](docs/OPERATIONS.md)
- [Verification evidence](docs/VERIFICATION.md)
- [Upstream references](docs/REFERENCES.md)
- [RL package notes](src/warehouse_rl/README.md)

## Safety and lifecycle notice

This is a simulation and research platform, not a safety-certified industrial
robot controller. Physical deployment requires rated emergency-stop hardware,
safety PLC/scanner integration, hazard analysis, site-specific validation, and
formal acceptance testing. Gazebo Classic reached end-of-life in January 2025;
migration to modern Gazebo should precede long-term production maintenance.
