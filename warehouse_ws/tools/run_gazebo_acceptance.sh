#!/usr/bin/env bash
set -eo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd -- "$script_dir/.." && pwd)
controller=${CONTROLLER:-classical}
model_path=${MODEL_PATH:-}
provider=${PROVIDER:-cpu}
gui=${GUI:-false}
task_timeout=${TASK_TIMEOUT:-120}
# Keep acceptance traffic and Gazebo entities isolated from any interactive
# stack the operator may already have running.  Callers may override either.
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$((100 + $$ % 100))}
gazebo_master_port=${GAZEBO_MASTER_PORT:-$((12000 + $$ % 1000))}
export GAZEBO_MASTER_URI=${GAZEBO_MASTER_URI:-http://127.0.0.1:${gazebo_master_port}}
source /opt/ros/humble/setup.bash
source "$workspace/install/setup.bash"
set -u

if [[ "$controller" != classical && "$controller" != rl ]]; then
  printf 'CONTROLLER must be classical or rl; got %s.\n' "$controller" >&2
  exit 2
fi
if [[ "$controller" == rl && ! -f "$model_path" ]]; then
  printf 'RL acceptance requires MODEL_PATH pointing to an existing ONNX model.\n' >&2
  exit 2
fi

test_dir=$(mktemp -d)
launcher_pid=''
cleanup() {
  status=$?
  if [[ -n "$launcher_pid" ]] && kill -0 "$launcher_pid" 2>/dev/null; then
    kill -INT -- "-$launcher_pid" 2>/dev/null || true
    for _ in $(seq 1 50); do
      kill -0 "$launcher_pid" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$launcher_pid" 2>/dev/null; then
      kill -TERM -- "-$launcher_pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "$launcher_pid" 2>/dev/null || break
        sleep 0.1
      done
    fi
    if kill -0 "$launcher_pid" 2>/dev/null; then
      kill -KILL -- "-$launcher_pid" 2>/dev/null || true
    fi
    wait "$launcher_pid" 2>/dev/null || true
  fi
  if (( status != 0 )); then
    printf 'FAILED: Gazebo acceptance exited with status %d. Diagnostics follow.\n' "$status" >&2
    for artifact in "$test_dir"/*; do
      [[ -f "$artifact" ]] || continue
      printf '\n--- %s ---\n' "$(basename "$artifact")" >&2
      tail -n 100 "$artifact" >&2 || true
    done
  fi
  rm -rf -- "$test_dir"
  return "$status"
}
trap cleanup EXIT INT TERM

# ros2 launch rejects an empty "model_path:=", so pass it only when set.
model_args=()
[[ -n "$model_path" ]] && model_args=(model_path:="$model_path")
setsid ros2 launch warehouse_gazebo system.launch.py \
  robot_count:=1 controller:="$controller" gui:="$gui" \
  "${model_args[@]}" provider:="$provider" \
  >"$test_dir/system.log" 2>&1 &
launcher_pid=$!

contains_line() {
  local expected=$1
  local content=$2
  grep -Fqx -- "$expected" <<<"$content"
}

for _ in $(seq 1 45); do
  services=$(timeout 20 ros2 service list --no-daemon 2>/dev/null || true)
  topics=$(timeout 20 ros2 topic list --no-daemon 2>/dev/null || true)
  if contains_line '/fleet/assign_task' "$services" &&
     contains_line '/robot_1/scan' "$topics" &&
     contains_line '/robot_1/odom' "$topics"; then
    break
  fi
  if ! kill -0 "$launcher_pid" 2>/dev/null; then
    printf 'Warehouse launch process exited before readiness.\n' >&2
    exit 3
  fi
  sleep 1
done
services=$(timeout 20 ros2 service list --no-daemon 2>/dev/null || true)
topics=$(timeout 20 ros2 topic list --no-daemon 2>/dev/null || true)
contains_line '/fleet/assign_task' "$services"
contains_line '/robot_1/scan' "$topics"
contains_line '/robot_1/odom' "$topics"
timeout 10 ros2 topic echo --no-daemon /robot_1/scan --once --field range_max >"$test_dir/scan.txt"
grep -q '12.0' "$test_dir/scan.txt"
timeout 10 ros2 topic echo --no-daemon /robot_1/odom --once >"$test_dir/odom.txt"

timeout "$task_timeout" ros2 topic echo --no-daemon /robot_1/task_result --once >"$test_dir/result.txt" &
result_pid=$!
sleep 1
ros2 service call /fleet/assign_task warehouse_interfaces/srv/AssignTask \
  "{task: {task_id: acceptance_001, pickup_pose: {header: {frame_id: robot_1/odom}, pose: {position: {x: -4.0, y: -4.5}, orientation: {w: 1.0}}}, dropoff_pose: {header: {frame_id: robot_1/odom}, pose: {position: {x: -3.0, y: -4.5}, orientation: {w: 1.0}}}, priority: 100, status: 0}, robot_id: robot_1}" \
  >"$test_dir/assignment.txt"
grep -q 'accepted=True' "$test_dir/assignment.txt"
wait "$result_pid"
grep -q '^outcome: 0$' "$test_dir/result.txt"
timeout 10 ros2 topic echo --no-daemon /robot_1/status --once >"$test_dir/status.txt"
grep -q '^state: 0$' "$test_dir/status.txt"
grep -q "^current_task_id: ''$" "$test_dir/status.txt"

printf 'SUCCESS: Gazebo %s control, LiDAR, assignment, physical motion, task result, and IDLE recovery passed (ROS_DOMAIN_ID=%s, GAZEBO_MASTER_URI=%s).\n' \
  "$controller" "$ROS_DOMAIN_ID" "$GAZEBO_MASTER_URI"
