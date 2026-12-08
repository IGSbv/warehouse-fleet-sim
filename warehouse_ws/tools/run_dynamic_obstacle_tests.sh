#!/usr/bin/env bash
# Run the warehouse robots against a moving (blind, person-sized) obstacle in
# Gazebo and report whether any robot collides.
#
#   bash tools/run_dynamic_obstacle_tests.sh
#   CONTROLLERS="rl" SCENARIOS="crossing" GUI=true bash tools/run_dynamic_obstacle_tests.sh
#
# Scenarios: crossing (pedestrian sweeps across the robot's aisle),
#            headon   (pedestrian walks down the rack aisle toward the robot),
#            fleet    (5 robots with crossing deliveries + the pedestrian).
# Results: tools/dynamic_test_results/<timestamp>/ (SUMMARY.txt, one JSON per run).
set -o pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$script_dir/.." && pwd)
MODEL_PATH=${MODEL_PATH:-/mnt/c/IsaacSim_RL/warehouse_rl/logs/2026-09-14_18-53-03/exported/warehouse_policy.onnx}
CONTROLLERS=${CONTROLLERS:-"rl classical"}
SCENARIOS=${SCENARIOS:-"crossing headon fleet"}
GUI=${GUI:-false}
# Optional: fixed ROS domain (so watch windows can attach) and a symlink that
# always points at the running test's launch log.
DOMAIN=${DOMAIN:-}
LOG_LINK=${LOG_LINK:-}
out_dir="$workspace/tools/dynamic_test_results/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out_dir"
source /opt/ros/humble/setup.bash
source "$workspace/install/setup.bash"
tester="$script_dir/dynamic_obstacle_test.py"
sdf="$script_dir/dynamic_obstacle.sdf"
echo "results -> $out_dir" | tee "$out_dir/STATUS.txt"

stop_launch() {
  local pid=$1 uri=$2
  kill -INT -- "-$pid" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
  kill -KILL -- "-$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  # Gazebo servers occasionally outlive their launch; kill only ours.
  for p in $(pgrep -f 'gzserver|gzclient'); do
    tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "GAZEBO_MASTER_URI=$uri" && kill -KILL "$p" 2>/dev/null
  done
  sleep 2
}

for controller in $CONTROLLERS; do
  for scenario in $SCENARIOS; do
    name="${controller}_${scenario}"
    robots=1; [[ $scenario == fleet ]] && robots=5
    export ROS_DOMAIN_ID=${DOMAIN:-$((100 + RANDOM % 100))}
    export GAZEBO_MASTER_URI="http://127.0.0.1:$((12000 + RANDOM % 1000))"
    echo "[$(date +%T)] START $name (robots=$robots)" | tee -a "$out_dir/STATUS.txt"
    extra=()
    [[ $controller == rl ]] && extra=(model_path:="$MODEL_PATH" provider:=cpu)
    setsid ros2 launch warehouse_gazebo system.launch.py robot_count:=$robots \
      controller:=$controller gui:=$GUI "${extra[@]}" > "$out_dir/$name.launch.log" 2>&1 &
    [[ -n $LOG_LINK ]] && ln -sfn "$out_dir/$name.launch.log" "$LOG_LINK"
    lp=$!
    ready=0
    for _ in $(seq 1 120); do
      topics=$(timeout 20 ros2 topic list --no-daemon 2>/dev/null); services=$(timeout 20 ros2 service list --no-daemon 2>/dev/null)
      if grep -qx "/robot_${robots}/odom" <<<"$topics" && grep -qx /fleet/assign_task <<<"$services"; then
        ready=1; break
      fi
      kill -0 $lp 2>/dev/null || break
      sleep 1
    done
    if (( ready )); then
      sleep 5
      read -r sx sy <<<"$(python3 "$tester" --print-start "$scenario")"
      timeout 90 ros2 run gazebo_ros spawn_entity.py -entity dyn_obs -file "$sdf" \
        -x "$sx" -y "$sy" -z 0.86 > "$out_dir/$name.spawn.log" 2>&1
      python3 "$tester" --scenario "$scenario" --controller "$controller" \
        --out "$out_dir/$name.json" > "$out_dir/$name.test.log" 2>&1
      tail -n 1 "$out_dir/$name.test.log" | tee -a "$out_dir/STATUS.txt"
    else
      printf '{"scenario":"%s","controller":"%s","verdict":"LAUNCH_FAILED"}\n' \
        "$scenario" "$controller" > "$out_dir/$name.json"
      echo "LAUNCH_FAILED: see $name.launch.log" | tee -a "$out_dir/STATUS.txt"
    fi
    stop_launch "$lp" "$GAZEBO_MASTER_URI"
    echo "[$(date +%T)] END $name" | tee -a "$out_dir/STATUS.txt"
  done
done
python3 "$tester" --summarize "$out_dir" | tee "$out_dir/SUMMARY.txt"
echo DONE | tee -a "$out_dir/STATUS.txt"
