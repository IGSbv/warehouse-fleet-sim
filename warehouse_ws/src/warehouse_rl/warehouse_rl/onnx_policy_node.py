"""Safety-bounded ONNX local planner for a namespaced warehouse robot.

The learned policy follows short A* waypoints. Independent LiDAR guards,
traffic permission, input freshness checks, and task-result reporting remain
active if the policy emits an unsafe or non-finite action.
"""

from __future__ import annotations

import hashlib
import json
import os
from math import atan2, cos, hypot, isclose, pi, sin, sqrt
from pathlib import Path
from time import monotonic

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path as PathMessage
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from warehouse_interfaces.msg import RobotStatus, Task, TaskResult
from warehouse_navigation.dynamic_guard import DynamicGuard, PeerState, peer_agents, rear_clearance
from warehouse_navigation.fleet_planning import PlanningContext, crowd_cells, parked_peer_positions, parking_spot
from warehouse_navigation.grid_map import WarehouseGridMap, static_clearance

from . import safety_shield
from .environment import EnvironmentConfig, observation_size
from .safety_shield import LidarSafetyShieldConfig, apply_lidar_safety_shield


BASE_OBSERVATION_SIZE = 41
TEMPORAL_LIDAR_BINS = 36
TEMPORAL_OBSERVATION_SIZE = BASE_OBSERVATION_SIZE + TEMPORAL_LIDAR_BINS


def _yaw(quaternion) -> float:
    return atan2(2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
                 1.0 - 2.0 * (quaternion.y ** 2 + quaternion.z ** 2))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as model_file:
        for block in iter(lambda: model_file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class OnnxPolicyNode(Node):
    def __init__(self) -> None:
        super().__init__('onnx_policy_node')
        self.declare_parameter('model_path', '')
        self.declare_parameter('robot_id', 'robot_1')
        self.declare_parameter('control_rate_hz', 10.0)
        self.declare_parameter('data_timeout_s', 0.75)
        self.declare_parameter('stop_distance', 0.42)
        self.declare_parameter('slow_distance', 0.85)
        self.declare_parameter('safety_turn_speed', 0.65)
        self.declare_parameter('robot_radius', 0.29)
        self.declare_parameter('collision_envelope_margin', 0.10)
        # These defaults are the static-warehouse production values recorded
        # in the composed-controller certificate. Launch files also pass them
        # explicitly so configuration drift fails visibly at the gate.
        self.declare_parameter('enable_ttc', False)
        self.declare_parameter('ttc_threshold', 0.80)
        self.declare_parameter('min_closing_speed', 0.05)
        self.declare_parameter('max_plausible_speed', 3.0)
        self.declare_parameter('history_length', 3)
        self.declare_parameter('provider', 'cpu')
        self.declare_parameter('require_validation', True)
        # Predictive dynamic-obstacle guard.  It is applied *after* the
        # certified static shield and can only slow, stop, turn in place or
        # back away slowly; the certified shield source and parameters are
        # unchanged, so the static certificate still verifies.
        self.declare_parameter('enable_dynamic_guard', True)
        self.declare_parameter('robot_count', 1)
        self.declare_parameter('robot_prefix', 'robot')
        self.declare_parameter('blocked_replan_s', 6.0)
        # Same fleet behaviour as the classical controller: park by the end
        # wall after a task, and step aside when the traffic coordinator says so.
        self.declare_parameter('park_after_task', True)
        self.declare_parameter('parking_y', 5.375)
        self.declare_parameter('step_aside_hold_s', 5.0)
        # The policy was trained to reach goals 1.8-3.1 m ahead; feeding it the
        # next 0.25 m grid cell gives almost no steering signal.  Track the A*
        # route with a pure-pursuit carrot this far ahead instead.
        self.declare_parameter('goal_lookahead_m', 1.5)
        # Probing the certified policy with ray-cast warehouse scans shows its
        # steering balances with the goal ~16 deg (10-20 deg) to the LEFT of
        # the heading in every lane (a curved approach that suits its short
        # training episodes).  While following a route that settles 0.3-0.4 m
        # right of the path and into the rack-face safety envelope.  The
        # carrot is therefore presented rotated by this trim so the policy's
        # equilibrium points at the real route.  Set 0.0 to disable.
        self.declare_parameter('goal_bearing_trim_rad', 0.28)
        # Training only presented goals roughly ahead of the robot (within
        # ~10 degrees).  When the route bearing leaves that distribution the
        # node turns in place (still through the shield and dynamic guard)
        # until the carrot is ahead again, then hands control back.
        self.declare_parameter('align_start_rad', 1.05)
        self.declare_parameter('align_stop_rad', 0.35)
        self.declare_parameter('align_turn_speed', 0.8)
        # Final docking: pickup/drop-off goals sit beside racks, so the last
        # metre requires facing a rack, which the lane-trained policy never
        # saw (it brakes and turns away).  Inside this radius of the *final*
        # goal a proportional go-to-goal law docks the robot instead.
        self.declare_parameter('terminal_approach_m', 1.2)
        self.declare_parameter('terminal_speed', 0.2)
        # Training-envelope gate.  The certified policy only saw straight lane
        # goals 1.8-3.1 m ahead with open space in front of it.  Outside that
        # envelope (corners, rack faces close ahead, route bearing off-axis,
        # goal close) a hand-written pure-pursuit route tracker drives instead.
        # Hysteresis: the policy takes over only after the envelope has held
        # for policy_enter_hold_s, and hands back as soon as the looser exit
        # limits are crossed.  Both paths go through the certified shield and
        # the dynamic guard.  Set enable_envelope_gate false to restore the
        # previous policy-everywhere behaviour.
        self.declare_parameter('enable_envelope_gate', True)
        self.declare_parameter('policy_enter_bearing_rad', 0.30)
        self.declare_parameter('policy_exit_bearing_rad', 0.60)
        self.declare_parameter('policy_enter_front_m', 1.80)
        self.declare_parameter('policy_exit_front_m', 1.30)
        self.declare_parameter('policy_enter_goal_m', 2.20)
        self.declare_parameter('policy_exit_goal_m', 1.60)
        self.declare_parameter('policy_min_straight_m', 1.40)
        self.declare_parameter('policy_enter_hold_s', 1.0)
        self.declare_parameter('tracker_speed', 0.45)  # = policy max_linear_speed; shield certified for it
        self.declare_parameter('tracker_lookahead_m', 0.6)
        self.declare_parameter('tracker_turn_gain', 2.0)
        self.robot_id = str(self.get_parameter('robot_id').value)
        self.config = EnvironmentConfig()
        model_path = Path(str(self.get_parameter('model_path').value))
        if not model_path.is_file():
            raise ValueError(f'model_path does not exist: {model_path}')
        if bool(self.get_parameter('require_validation').value):
            self._verify_validation(model_path)
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as error:
            raise RuntimeError('Install ONNX Runtime: python3 -m pip install --user onnxruntime.') from error
        provider = str(self.get_parameter('provider').value).lower()
        available = ort.get_available_providers()
        providers = (['CUDAExecutionProvider', 'CPUExecutionProvider']
                     if provider == 'cuda' and 'CUDAExecutionProvider' in available
                     else ['CPUExecutionProvider'])
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        model_input, model_output = self.session.get_inputs()[0], self.session.get_outputs()[0]
        input_size = model_input.shape[-1]
        output_size = model_output.shape[-1]
        if input_size not in (TEMPORAL_OBSERVATION_SIZE, str(TEMPORAL_OBSERVATION_SIZE)) or output_size not in (2, '2'):
            raise ValueError(f'Policy contract mismatch: input={model_input.shape}, output={model_output.shape}')
        self.input_name = model_input.name
        self.grid = WarehouseGridMap()
        self.planning = PlanningContext(self.grid)
        self.home: tuple[float, float] | None = None
        self.evade: dict | None = None
        self._last_avoid_at = -1e9
        self._last_layer_replan_at = -1e9
        self.pose: tuple[float, float, float] | None = None
        self.velocity = np.zeros(2, dtype=np.float32)
        self.battery = 1.0
        self.goal: PoseStamped | None = None
        self.dropoff_goal: PoseStamped | None = None
        self.pending_goal: PoseStamped | None = None
        self.waypoints: list[PoseStamped] = []
        self.waypoint_index = 0
        self.active_task_id = ''
        self.ranges: np.ndarray | None = None
        self.scan_angles: np.ndarray | None = None
        self.history_length = int(self.get_parameter('history_length').value)
        self.lidar_history = np.zeros((self.history_length, TEMPORAL_LIDAR_BINS), dtype=np.float32)
        self.history_index = 0
        self.history_primed = False
        self.shield_previous_scan_at = 0.0
        # The 77-input policy appends one normalized temporal channel per
        # resampled LiDAR ray.  The first valid control cycle uses zero deltas;
        # later cycles use current_scan - previous_scan.
        self.previous_lidar_bins: np.ndarray | None = None
        self.last_odom_at = 0.0
        self.last_scan_at = 0.0
        self.traffic_permitted = True
        self._watchdog_announced = False
        self._last_shield_log_at = 0.0
        self.guard_enabled = bool(self.get_parameter('enable_dynamic_guard').value)
        self._aligning = False
        self._policy_active = False
        self._envelope_since: float | None = None
        self._debug = os.environ.get('WAREHOUSE_RL_DEBUG', '') == '1'
        self._last_debug_at = 0.0
        self.guard = DynamicGuard()
        self.peers: dict[str, PeerState] = {}
        self._last_replan_at = -1e9
        self._last_guard_log_at = -1e9
        # Per-stage time/distance accounting (logged as STAGE_STATS lines) so
        # fleet runs can be broken down into align / policy / dock / guard /
        # traffic time without a debugger.
        self._stats: dict[str, float] = {}
        self._stats_last_at: float | None = None
        self._stats_stage = ''
        self._stats_logged_at = 0.0

        assignment_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.command_publisher = self.create_publisher(Twist, 'cmd_vel', 10)
        self.path_publisher = self.create_publisher(PathMessage, 'global_path', 10)
        self.result_publisher = self.create_publisher(TaskResult, 'task_result', 10)
        self.create_subscription(Odometry, 'odom', self._on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(RobotStatus, 'status', self._on_status, 10)
        self.create_subscription(PoseStamped, 'navigation_goal', self._on_non_task_goal, assignment_qos)
        self.create_subscription(PoseStamped, 'charging_goal', self._on_non_task_goal, assignment_qos)
        self.create_subscription(Task, 'assigned_task', self._on_task, assignment_qos)
        self.create_subscription(Bool, 'traffic_permitted', self._on_permission, 10)
        self.create_subscription(PathMessage, 'traffic_avoid', self._on_avoid, 10)
        prefix = str(self.get_parameter('robot_prefix').value)
        for index in range(1, int(self.get_parameter('robot_count').value) + 1):
            peer_id = f'{prefix}_{index}'
            if peer_id == self.robot_id:
                continue
            self.peers[peer_id] = PeerState()
            self.create_subscription(Odometry, f'/{peer_id}/odom',
                                     lambda m, pid=peer_id: self._on_peer_odom(pid, m),
                                     qos_profile_sensor_data)
            self.create_subscription(PathMessage, f'/{peer_id}/global_path',
                                     lambda m, pid=peer_id: self._on_peer_path(pid, m), 10)
        self.create_timer(1.0 / float(self.get_parameter('control_rate_hz').value), self._control)
        self.create_timer(1.0, self._publish_remaining_path)
        self.get_logger().info(
            f'Loaded validated policy {model_path.name} with {self.session.get_providers()[0]}.')

    def _verify_validation(self, model_path: Path) -> None:
        validation_path = model_path.with_suffix('.validation.json')
        if not validation_path.is_file():
            raise ValueError(f'Missing policy validation report: {validation_path}')
        report = json.loads(validation_path.read_text(encoding='utf-8'))
        if report.get('status') != 'PASS' or report.get('model_sha256') != _sha256(model_path):
            raise ValueError(f'Policy has no matching PASS validation: {validation_path}')
        if report.get('observation_size') != TEMPORAL_OBSERVATION_SIZE or report.get('action_size') != 2:
            raise ValueError(f'Validation report has an incompatible observation/action contract: {validation_path}')
        certification_scope = report.get('certification_scope')
        accepted_scopes = {
            'onnx_plus_ros_safety_shield',
            'onnx_plus_static_ros_safety_shield',
        }
        if certification_scope not in accepted_scopes:
            raise ValueError('Policy must be certified as a composed ONNX plus ROS safety-shield controller.')
        if report.get('schema_version') != 3:
            raise ValueError('Policy requires the fault-attribution certification schema version 3.')
        attribution = report.get('fault_attribution')
        if not isinstance(attribution, dict) or not attribution.get('enabled') or not attribution.get('physical_contacts_retained'):
            raise ValueError('Validation report has no auditable hard-stop fault attribution.')
        thresholds = report.get('thresholds')
        if (not isinstance(thresholds, dict)
                or float(thresholds.get('min_clear_success', 0.0)) < 0.90
                or float(thresholds.get('max_collision_rate', 1.0)) > 0.10
                or (certification_scope == 'onnx_plus_ros_safety_shield'
                    and float(thresholds.get('min_obstacle_success', 0.0)) < 0.20)):
            raise ValueError('Validation report used weaker than approved acceptance thresholds.')
        if certification_scope == 'onnx_plus_static_ros_safety_shield':
            constraints = report.get('deployment_constraints')
            if (not isinstance(constraints, dict)
                    or not constraints.get('static_obstacles_only')
                    or constraints.get('ttc_enabled')
                    or constraints.get('dynamic_obstacle_stage_is_gating')
                    or report.get('gating_stages') != ['clear']):
                raise ValueError('Static-only certification constraints are missing or inconsistent.')
        shield_report = report.get('safety_shield')
        if not isinstance(shield_report, dict):
            raise ValueError('Validation report has no safety-shield evidence.')
        deployed_shield_source = Path(safety_shield.__file__).resolve()
        if shield_report.get('source_sha256') != _sha256(deployed_shield_source):
            raise ValueError('Certified and deployed safety-shield source hashes do not match.')
        certified_parameters = shield_report.get('parameters')
        expected_parameters = {
            **self._shield_config().to_dict(),
            'max_linear_speed': self.config.max_linear_speed,
            'max_angular_speed': self.config.max_angular_speed,
        }
        if not isinstance(certified_parameters, dict) or set(certified_parameters) != set(expected_parameters):
            raise ValueError('Certified safety-shield parameter contract is incomplete.')
        mismatches = {
            name: {'certified': certified_parameters[name], 'deployed': value}
            for name, value in expected_parameters.items()
            if not isclose(
                float(certified_parameters[name]), float(value),
                rel_tol=0.0, abs_tol=1.0e-9,
            )
        }
        if mismatches:
            raise ValueError(
                'Certified and deployed safety-shield parameters do not match: '
                f'{mismatches}')

    def _shield_config(self) -> LidarSafetyShieldConfig:
        stop_distance = float(self.get_parameter('stop_distance').value)
        return LidarSafetyShieldConfig(
            stop_distance=stop_distance,
            slow_distance=max(stop_distance + 0.01, float(self.get_parameter('slow_distance').value)),
            safety_turn_speed=float(self.get_parameter('safety_turn_speed').value),
            robot_radius=float(self.get_parameter('robot_radius').value),
            collision_envelope_margin=float(self.get_parameter('collision_envelope_margin').value),
            enable_ttc=bool(self.get_parameter('enable_ttc').value),
            ttc_threshold=float(self.get_parameter('ttc_threshold').value),
            min_closing_speed=float(self.get_parameter('min_closing_speed').value),
            max_plausible_speed=float(self.get_parameter('max_plausible_speed').value),
            history_length=int(self.get_parameter('history_length').value),
        )

    def _on_peer_odom(self, peer_id: str, message: Odometry) -> None:
        state = self.peers[peer_id]
        state.x, state.y = message.pose.pose.position.x, message.pose.pose.position.y
        state.yaw = _yaw(message.pose.pose.orientation)
        state.speed = message.twist.twist.linear.x
        state.stamp = monotonic()

    def _on_peer_path(self, peer_id: str, message: PathMessage) -> None:
        self.peers[peer_id].path = [(pose.pose.position.x, pose.pose.position.y) for pose in message.poses]

    def _on_odom(self, message: Odometry) -> None:
        position = message.pose.pose.position
        first_pose = self.pose is None
        self.pose = (position.x, position.y, _yaw(message.pose.pose.orientation))
        self.velocity[:] = (message.twist.twist.linear.x, message.twist.twist.angular.z)
        self.last_odom_at = monotonic()
        if self.home is None:
            parking_y = float(self.get_parameter('parking_y').value)
            self.home = parking_spot(self.robot_id, (position.x, position.y), parking_y)
        if first_pose and self.pending_goal is not None:
            pending, self.pending_goal = self.pending_goal, None
            self._plan_to(pending)

    def _on_scan(self, message: LaserScan) -> None:
        values = np.asarray(message.ranges, dtype=np.float32)
        if values.size < self.config.lidar_bins or not np.isfinite(message.angle_increment):
            self.ranges = None
            self.previous_lidar_bins = None
            self.lidar_history.fill(0.0)
            self.history_primed = False
            self.history_index = 0
            self.shield_previous_scan_at = 0.0
            return
        maximum = float(message.range_max) if np.isfinite(message.range_max) else self.config.lidar_max_range
        invalid = np.isnan(values) | (values < message.range_min)
        values[np.isposinf(values)] = maximum
        values[np.isneginf(values) | invalid] = 0.0
        next_ranges = np.clip(values, 0.0, min(maximum, self.config.lidar_max_range))
        next_angles = message.angle_min + np.arange(values.size, dtype=np.float32) * message.angle_increment
        scan_time = monotonic()
        same_scan_layout = (
            self.ranges is not None
            and self.scan_angles is not None
            and self.ranges.shape == next_ranges.shape
            and np.allclose(self.scan_angles, next_angles, rtol=0.0, atol=1.0e-6)
        )
        if same_scan_layout:
            self.shield_previous_scan_at = self.last_scan_at
        else:
            self.history_primed = False
            self.history_index = 0
            self.shield_previous_scan_at = 0.0
        self.ranges = next_ranges
        self.scan_angles = next_angles
        self.last_scan_at = scan_time
        if self.guard_enabled and self.pose is not None:
            guard_ranges = np.where(invalid | np.isneginf(np.asarray(message.ranges, dtype=np.float32)),
                                    np.inf, next_ranges)
            peers = [(p.x, p.y) for p in self.peers.values() if scan_time - p.stamp <= 1.0]
            self.guard.on_scan(scan_time, self.pose, guard_ranges, next_angles, peers)
            self.planning.layer.update(scan_time, self.pose, guard_ranges, next_angles,
                                      self.guard.tracker.stationary_points(scan_time, self.planning.layer.min_still_s))

    def _on_status(self, message: RobotStatus) -> None:
        self.battery = float(np.clip(message.battery_percentage / 100.0, 0.0, 1.0))

    def _on_permission(self, message: Bool) -> None:
        self.traffic_permitted = bool(message.data)

    def _on_non_task_goal(self, message: PoseStamped) -> None:
        self.active_task_id = ''
        self.dropoff_goal = None
        self.evade = None
        self._plan_to(message)

    def _parked_peers(self, now: float):
        return parked_peer_positions(self.peers, now)

    def _pose_goal(self, x: float, y: float) -> PoseStamped:
        goal = PoseStamped()
        goal.header.frame_id = f'{self.robot_id}/odom'
        goal.pose.position.x, goal.pose.position.y = x, y
        goal.pose.orientation.w = 1.0
        return goal

    def _on_avoid(self, message: PathMessage) -> None:
        """Traffic coordinator: route around these cells, or step aside."""
        if self.pose is None:
            return
        now = monotonic()
        cells = {self.grid.world_to_cell(p.pose.position.x, p.pose.position.y) for p in message.poses}
        self.planning.set_avoid(cells, now)
        resume = self.evade['resume'] if self.evade else (self.waypoints[-1] if self.waypoints else None)
        # A second order soon after the first means the reroute did not get
        # this robot out of the way: step aside instead.
        repeated = now - self._last_avoid_at < 30.0
        self._last_avoid_at = now
        # Standing inside the keep-out area: a reroute would start by sliding
        # past the other robot (the guard stops that), so step aside first.
        repeated = repeated or self.grid.world_to_cell(self.pose[0], self.pose[1]) in cells
        if resume is not None and self.evade is None and not repeated:
            route = self.planning.plan(now, self.pose, (resume.pose.position.x, resume.pose.position.y),
                                      self._parked_peers(now))
            if route:
                self._plan_to(resume, keep_on_failure=True)
                self.get_logger().info(f'{self.robot_id}: traffic avoid: rerouted around {len(cells)} cells '
                                       f'({len(route)} waypoints).')
                return
        target = self.planning.step_aside_cell(now, self.pose, cells, self._parked_peers(now),
                                               crowd=crowd_cells(self.grid, self.peers, now))
        if target is None:
            self.get_logger().warning(f'{self.robot_id}: traffic avoid: no route and no free spot to step aside.')
            return
        blocked = self.planning.blocked(now, self.pose, self._parked_peers(now)) - cells
        dropoff = self.dropoff_goal
        self._plan_to(self._pose_goal(*target), blocked, keep_on_failure=True, use_context=False)
        self.dropoff_goal = dropoff
        self.evade = {'resume': resume, 'hold_until': None}
        self.get_logger().info(f'{self.robot_id}: traffic avoid: stepping aside to '
                               f'({target[0]:.2f}, {target[1]:.2f}) to let others pass.')

    def _go_home(self) -> None:
        if (not bool(self.get_parameter('park_after_task').value) or self.home is None or self.pose is None
                or hypot(self.home[0] - self.pose[0], self.home[1] - self.pose[1]) < 0.3):
            return
        self._plan_to(self._pose_goal(*self.home), keep_on_failure=True)

    def _hold_aside(self, now: float) -> bool:
        """While stepping aside: True when this control cycle is consumed."""
        if self.evade is None or self.evade['hold_until'] is None:
            return False
        if now < self.evade['hold_until']:
            stop = Twist()
            self._apply_dynamic_guard(stop)
            self.command_publisher.publish(stop)
            return True
        resume, self.evade = self.evade['resume'], None
        if resume is not None:
            self._plan_to(resume)
            self.get_logger().info(f'{self.robot_id}: resuming route after stepping aside.')
        else:
            self._go_home()
        return True

    def _on_task(self, task: Task) -> None:
        self.active_task_id = task.task_id
        self.dropoff_goal = task.dropoff_pose
        self.evade = None
        self.get_logger().info(
            f'Received task {task.task_id!r}: pickup=('
            f'{task.pickup_pose.pose.position.x:.2f}, {task.pickup_pose.pose.position.y:.2f}), '
            f'dropoff=({task.dropoff_pose.pose.position.x:.2f}, '
            f'{task.dropoff_pose.pose.position.y:.2f}).')
        self._plan_to(task.pickup_pose)

    def _plan_to(self, final_goal: PoseStamped, blocked=(), keep_on_failure: bool = False,
                 use_context: bool = True) -> None:
        expected_frame = f'{self.robot_id}/odom'
        if final_goal.header.frame_id not in ('', expected_frame):
            self._fail_task(f'Goal frame {final_goal.header.frame_id!r} is not {expected_frame!r}.')
            return
        if self.pose is None:
            self.pending_goal = final_goal
            return
        goal_xy = (final_goal.pose.position.x, final_goal.pose.position.y)
        cells = []
        if use_context:
            now = monotonic()
            cells = self.planning.plan(now, self.pose, goal_xy, self._parked_peers(now), blocked)
        if not cells and (not use_context or not keep_on_failure):
            cells = self.grid.astar(
                self.grid.world_to_cell(self.pose[0], self.pose[1]),
                self.grid.world_to_cell(*goal_xy),
                blocked,
            )
        if not cells and keep_on_failure:
            return
        if not cells:
            self._fail_task('No collision-free A* route to goal.')
            return
        path = PathMessage()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = expected_frame
        self.waypoints = []
        for cell in cells[1:]:
            x_position, y_position = self.grid.cell_to_world(cell)
            waypoint = PoseStamped()
            waypoint.header = path.header
            waypoint.pose.position.x = x_position
            waypoint.pose.position.y = y_position
            waypoint.pose.orientation.w = 1.0
            self.waypoints.append(waypoint)
            path.poses.append(waypoint)
        exact_goal = PoseStamped()
        exact_goal.header = path.header
        exact_goal.pose = final_goal.pose
        self.waypoints.append(exact_goal)
        path.poses.append(exact_goal)
        self.waypoint_index = 0
        self.goal = self.waypoints[0]
        self.path_publisher.publish(path)
        self.get_logger().info(
            f'Planned {len(self.waypoints)} waypoints to '
            f'({final_goal.pose.position.x:.2f}, {final_goal.pose.position.y:.2f}).')

    def _account(self, now: float, stage: str, commanded: float = 0.0,
                 shield_cut: bool = False, guard_cut: bool = False) -> None:
        """Accumulate time and odometry distance per control stage."""
        if self._stats_last_at is not None:
            dt = min(0.5, now - self._stats_last_at)
            st = self._stats
            st[stage + '_t'] = st.get(stage + '_t', 0.0) + dt
            st[stage + '_d'] = st.get(stage + '_d', 0.0) + abs(float(self.velocity[0])) * dt
            st[stage + '_cmd'] = st.get(stage + '_cmd', 0.0) + commanded * dt
            if shield_cut:
                st[stage + '_shield_t'] = st.get(stage + '_shield_t', 0.0) + dt
            if guard_cut:
                st[stage + '_guard_t'] = st.get(stage + '_guard_t', 0.0) + dt
            if stage != self._stats_stage:
                st['switches'] = st.get('switches', 0.0) + 1.0
        self._stats_last_at = now
        self._stats_stage = stage
        if now - self._stats_logged_at >= 10.0:
            self._stats_logged_at = now
            body = ' '.join(f'{k}={v:.1f}' for k, v in sorted(self._stats.items()))
            self.get_logger().info(f'STAGE_STATS {body}')

    def _control(self) -> None:
        timeout = float(self.get_parameter('data_timeout_s').value)
        now = monotonic()
        if self.pose is not None and self._hold_aside(now):
            self._account(now, 'aside')
            return
        idle = self.goal is None
        ready = (self.pose is not None and self.goal is not None and self.ranges is not None and
                 now - self.last_odom_at <= timeout and now - self.last_scan_at <= timeout)
        if not ready or not self.traffic_permitted:
            # Do not compare a newly resumed scan with data captured before a
            # watchdog or traffic stop; the elapsed interval is not one
            # control period and would produce a misleading velocity cue.
            self.previous_lidar_bins = None
            self.history_primed = False
            self.history_index = 0
            self.shield_previous_scan_at = 0.0
            self._account(now, 'idle' if idle else 'traffic' if ready else 'nodata')
            if ready:
                # Holding for traffic: the guard may still back away slowly
                # from a person walking into the robot.
                stop = Twist()
                self._apply_dynamic_guard(stop)
                self.command_publisher.publish(stop)
                return
            self._stop()
            if not ready and not self._watchdog_announced:
                self.get_logger().warning('Motion inhibited: waiting for fresh odometry, LiDAR, and goal data.')
                self._watchdog_announced = True
            return
        self._watchdog_announced = False
        self._skip_passed_waypoints()
        if self._at_goal():
            self._advance_waypoint_or_mission()
            return
        state, front_clearance = self._observation()
        action = np.asarray(self.session.run(None, {self.input_name: state[None, :]})[0][0], dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            self.get_logger().error('Policy emitted an invalid action; stopping robot.')
            self._stop()
            return
        command = Twist()
        command.linear.x = float((np.clip(action[0], -1.0, 1.0) + 1.0) * 0.5 * self.config.max_linear_speed)
        command.angular.z = float(np.clip(action[1], -1.0, 1.0) * self.config.max_angular_speed)
        bearing = self._carrot_bearing()
        final = self.waypoints[-1].pose.position
        final_distance = hypot(final.x - self.pose[0], final.y - self.pose[1])
        terminal = final_distance <= float(self.get_parameter('terminal_approach_m').value)
        gated = bool(self.get_parameter('enable_envelope_gate').value)
        if terminal:
            # No shelf fits between two free cells this close, so dock
            # straight at the final goal.
            self.waypoint_index = len(self.waypoints) - 1
            self.goal = self.waypoints[-1]
            bearing = self._carrot_bearing()
            self._aligning = False
            self._policy_active = False
            self._envelope_since = None
            command.angular.z = float(np.clip(2.0 * bearing, -1.0, 1.0))
            command.linear.x = (0.0 if abs(bearing) > 0.6 else float(
                self.get_parameter('terminal_speed').value
                * max(0.0, cos(bearing)) * min(1.0, final_distance / 0.4 + 0.25)))
            stage = 'dock'
        elif gated:
            self._update_envelope(now, bearing, front_clearance, final_distance)
            if self._policy_active:
                stage = 'policy'
            else:
                # The tracker follows the clearance-weighted A* route closely:
                # the policy's 1.5 m carrot cuts rack corners into the certified
                # shield envelope, which then hard-stops the robot for good
                # (RL headon, 2026-12-08 22:33).
                bearing = self._carrot_bearing(float(self.get_parameter('tracker_lookahead_m').value))
                self._track_route(command, bearing)
                stage = 'tracker'
        else:
            if abs(bearing) > float(self.get_parameter('align_start_rad').value):
                self._aligning = True
            elif abs(bearing) < float(self.get_parameter('align_stop_rad').value):
                self._aligning = False
            if self._aligning:
                command.linear.x = 0.0
                command.angular.z = float(np.copysign(
                    float(self.get_parameter('align_turn_speed').value), bearing))
            stage = 'align' if self._aligning else 'policy'
        before = (command.linear.x, command.angular.z)
        self._apply_lidar_safety(command, front_clearance)
        shielded = (command.linear.x, command.angular.z)
        self._apply_dynamic_guard(command)
        self.command_publisher.publish(command)
        self._account(now, stage, before[0],
                      shield_cut=shielded[0] < before[0] - 0.02,
                      guard_cut=command.linear.x < shielded[0] - 0.02 or command.linear.x < 0.0)
        if self._debug and now - self._last_debug_at >= 1.0:
            self._last_debug_at = now
            self.get_logger().info(
                f'DEBUG pose=({self.pose[0]:.2f},{self.pose[1]:.2f},{self.pose[2]:.2f}) stage={stage} '
                f'carrot={tuple(round(c, 2) for c in self._carrot())} bearing={bearing:.2f} '
                f'front={front_clearance:.2f} cmd={before[0]:.2f},{before[1]:.2f} '
                f'shield={shielded[0]:.2f},{shielded[1]:.2f} out={command.linear.x:.2f},{command.angular.z:.2f} '
                f'permitted={self.traffic_permitted}')

    def _straight_ahead(self) -> float:
        """Route length ahead before the first corner sharper than 30 deg."""
        previous = (self.pose[0], self.pose[1])
        route = self._route_ahead()
        length = 0.0
        heading = None
        for point in route:
            segment = hypot(point[0] - previous[0], point[1] - previous[1])
            if segment < 1e-6:
                continue
            direction = atan2(point[1] - previous[1], point[0] - previous[0])
            if heading is not None and abs(atan2(sin(direction - heading), cos(direction - heading))) > 0.52:
                break
            heading = direction if heading is None else heading
            length += segment
            previous = point
        return length

    def _update_envelope(self, now: float, bearing: float, front: float, goal_distance: float) -> None:
        """Hand the policy control only inside its training envelope."""
        param = lambda name: float(self.get_parameter(name).value)  # noqa: E731
        if self._policy_active:
            if (abs(bearing) > param('policy_exit_bearing_rad') or front < param('policy_exit_front_m')
                    or goal_distance < param('policy_exit_goal_m')
                    or self._straight_ahead() < param('policy_min_straight_m') - 0.4):
                self._policy_active = False
                self._envelope_since = None
            return
        inside = (abs(bearing) <= param('policy_enter_bearing_rad') and front >= param('policy_enter_front_m')
                  and goal_distance >= param('policy_enter_goal_m')
                  and self._straight_ahead() >= param('policy_min_straight_m'))
        if not inside:
            self._envelope_since = None
            return
        if self._envelope_since is None:
            self._envelope_since = now
        if now - self._envelope_since >= param('policy_enter_hold_s'):
            self._policy_active = True

    def _track_route(self, command: Twist, bearing: float) -> None:
        """Pure-pursuit route tracker used outside the policy envelope.

        Turns in place when the carrot is more than ~35 deg off the heading,
        otherwise drives at ``tracker_speed`` scaled by cos(bearing).
        """
        gain = float(self.get_parameter('tracker_turn_gain').value)
        command.angular.z = float(np.clip(gain * bearing, -1.0, 1.0))
        command.linear.x = (0.0 if abs(bearing) > 0.6 else float(
            self.get_parameter('tracker_speed').value * max(0.0, cos(bearing))))

    def _apply_dynamic_guard(self, command: Twist) -> None:
        """Post-filter the shielded command against predicted moving obstacles."""
        if not self.guard_enabled or self.pose is None or self.ranges is None:
            return
        now = monotonic()
        path_ahead = [(w.pose.position.x, w.pose.position.y) for w in self.waypoints[self.waypoint_index:]]
        decision = self.guard.filter(
            now, self.pose, command.linear.x, command.angular.z, path_ahead,
            peer_agents(self.robot_id, self.peers, now),
            rear_clearance(self.ranges, self.scan_angles))
        envelope = (float(self.get_parameter('robot_radius').value)
                    + float(self.get_parameter('collision_envelope_margin').value))
        if decision.linear < 0.0 and np.min(self.ranges[self.ranges > 0.0], initial=np.inf) <= envelope:
            # Never replace a certified envelope hard stop with motion.
            decision = type(decision)(0.0, 0.0, 'stop', decision.reason, decision.blockers,
                                      decision.stopped_for_s)
        command.linear.x = float(min(command.linear.x, decision.linear)
                                 if decision.linear >= 0.0 else decision.linear)
        command.angular.z = float(decision.angular if decision.mode in ('stop', 'reverse')
                                  else command.angular.z)
        if decision.mode != 'go' and now - self._last_guard_log_at > 2.0:
            self.get_logger().info(f'Dynamic guard {decision.mode}: {decision.reason}')
            self._last_guard_log_at = now
        self._replan_if_blocked(decision, now)

    def _replan_if_blocked(self, decision, now: float) -> None:
        if (decision.mode not in ('stop', 'turn') or not decision.blockers or not self.waypoints
                or self.evade is not None
                or decision.stopped_for_s < float(self.get_parameter('blocked_replan_s').value)
                or now - self._last_replan_at < 8.0):
            return
        self._last_replan_at = now
        blocked = set()
        for bx, by in decision.blockers:
            for x_index in range(self.grid.spec.width):
                for y_index in range(self.grid.spec.height):
                    cx, cy = self.grid.cell_to_world((x_index, y_index))
                    if hypot(cx - bx, cy - by) < 0.75:
                        blocked.add((x_index, y_index))
        final_goal = self.waypoints[-1]
        before = len(self.waypoints) - self.waypoint_index
        self._plan_to(final_goal, blocked, keep_on_failure=True)
        self.get_logger().info(
            f'Blocked for {decision.stopped_for_s:.1f}s; replanned around '
            f'{len(decision.blockers)} stationary obstacle(s) ({before} -> '
            f'{len(self.waypoints) - self.waypoint_index} waypoints).')

    def _publish_remaining_path(self) -> None:
        if self.pose is None:
            return
        path = PathMessage()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = f'{self.robot_id}/odom'
        now = monotonic()
        if (self.goal is not None and self.waypoints and self.evade is None
                and now - self._last_layer_replan_at > 2.0
                and self.planning.route_blocked(
                    now, self.pose, [(w.pose.position.x, w.pose.position.y)
                                     for w in self.waypoints[self.waypoint_index:]], self._parked_peers(now))):
            self._last_layer_replan_at = now
            before = len(self.waypoints) - self.waypoint_index
            dropoff = self.dropoff_goal
            self._plan_to(self.waypoints[-1], keep_on_failure=True)
            self.dropoff_goal = dropoff
            self.get_logger().info(f'{self.robot_id}: replanned around obstacle seen by LiDAR '
                                   f'({before} -> {len(self.waypoints) - self.waypoint_index} waypoints).')
        if self.goal is not None and self.waypoints:
            current = PoseStamped()
            current.header = path.header
            current.pose.position.x, current.pose.position.y = self.pose[0], self.pose[1]
            current.pose.orientation.w = 1.0
            path.poses = [current] + list(self.waypoints[self.waypoint_index:])
        self.path_publisher.publish(path)

    def _advance_waypoint_or_mission(self) -> None:
        self.waypoint_index += 1
        if self.waypoint_index < len(self.waypoints):
            self.goal = self.waypoints[self.waypoint_index]
            return
        if self.evade is not None:
            self.goal = None
            self.waypoints = []
            self._stop()
            self.evade['hold_until'] = monotonic() + float(self.get_parameter('step_aside_hold_s').value)
            return
        if self.dropoff_goal is not None:
            next_goal, self.dropoff_goal = self.dropoff_goal, None
            self.get_logger().info(
                f'Task {self.active_task_id!r} pickup reached; planning drop-off.')
            self._plan_to(next_goal)
            return
        self.goal = None
        self.waypoints = []
        self._stop()
        if self.active_task_id:
            self.get_logger().info(
                f'Task {self.active_task_id!r} drop-off reached; reporting success.')
            self._publish_result(TaskResult.SUCCEEDED, 'Pickup and drop-off goals reached.')
            self._go_home()

    def _apply_lidar_safety(self, command: Twist, front_clearance: float) -> None:
        shield_config = self._shield_config()
        shield_ranges, shield_angles = self._policy_scan(self.ranges)
        
        self.lidar_history[self.history_index] = shield_ranges
        if not self.history_primed and self.history_index == self.history_length - 1:
            self.history_primed = True
            
        shield_delta_time = (
            self.last_scan_at - self.shield_previous_scan_at
            if self.shield_previous_scan_at > 0.0 else None
        )
        
        shielded = apply_lidar_safety_shield(
            command.linear.x,
            command.angular.z,
            shield_ranges,
            shield_angles,
            self.config.max_linear_speed,
            shield_config,
            history_buffer=self.lidar_history if self.history_primed else None,
            head_index=self.history_index,
            delta_time_s=shield_delta_time,
        )
        
        self.history_index = (self.history_index + 1) % self.history_length
        if abs(shielded.front_clearance - front_clearance) > 1.0e-5:
            raise RuntimeError('LiDAR safety shield and observation front-clearance calculations diverged.')
        command.linear.x = shielded.linear_velocity
        command.angular.z = shielded.angular_velocity
        now = monotonic()
        if shielded.hard_stopped and now - self._last_shield_log_at >= 2.0:
            reasons = []
            if shielded.ttc_emergency:
                reasons.append(f'TTC={shielded.minimum_ttc:.3f}s')
            if shielded.envelope_emergency:
                reasons.append('footprint-envelope intrusion')
            self.get_logger().warning(
                'Safety shield hard stop: ' + ', '.join(reasons))
            self._last_shield_log_at = now

    def _policy_scan(self, ranges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resample a dense ROS scan to the certified 36-ray shield contract."""
        target_angles = np.linspace(
            -pi, pi, self.config.lidar_bins, endpoint=False, dtype=np.float32
        )
        differences = np.abs(np.arctan2(
            np.sin(self.scan_angles[:, None] - target_angles[None, :]),
            np.cos(self.scan_angles[:, None] - target_angles[None, :]),
        ))
        return ranges[np.argmin(differences, axis=0)], target_angles

    def _skip_passed_waypoints(self) -> None:
        """Advance past intermediate waypoints the robot has reached or passed."""
        x_position, y_position, _ = self.pose
        while self.waypoint_index < len(self.waypoints) - 1:
            current = self.waypoints[self.waypoint_index].pose.position
            following = self.waypoints[self.waypoint_index + 1].pose.position
            reached = hypot(current.x - x_position, current.y - y_position) <= 0.35
            passed = ((following.x - current.x) * (x_position - current.x)
                      + (following.y - current.y) * (y_position - current.y)) > 0.0
            if not (reached or passed):
                break
            self.waypoint_index += 1
        self.goal = self.waypoints[self.waypoint_index]

    def _carrot_bearing(self, lookahead: float | None = None) -> float:
        carrot_x, carrot_y = self._carrot(lookahead)
        x_position, y_position, yaw = self.pose
        heading = atan2(carrot_y - y_position, carrot_x - x_position)
        return atan2(sin(heading - yaw), cos(heading - yaw))

    @staticmethod
    def _line_clear(a: tuple[float, float], b: tuple[float, float], clearance: float) -> bool:
        length = hypot(b[0] - a[0], b[1] - a[1])
        steps = max(1, int(length / 0.1))
        return all(static_clearance(a[0] + (b[0] - a[0]) * k / steps,
                                    a[1] + (b[1] - a[1]) * k / steps) >= clearance
                   for k in range(steps + 1))

    @staticmethod
    def _within_corridor(a, skipped, b, tolerance: float) -> bool:
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = hypot(dx, dy)
        if length < 1e-9:
            return True
        return all(abs(dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / length <= tolerance for p in skipped)

    def _route_ahead(self, window: int = 20) -> list[tuple[float, float]]:
        """Remaining A* route with grid staircases pulled straight.

        Vertices are joined while every skipped vertex stays within 0.2 m of
        the shortcut (removing 0.25 m grid staircases but keeping the lane A*
        chose) and the shortcut keeps 0.45 m from shelves and walls.  The
        remaining vertices are real corners, e.g. around a rack end.
        """
        points = [(w.pose.position.x, w.pose.position.y)
                  for w in self.waypoints[self.waypoint_index:self.waypoint_index + window]]
        anchor = (self.pose[0], self.pose[1])
        route = []
        i = 0
        while i < len(points):
            j = i
            while (j + 1 < len(points)
                   and self._within_corridor(anchor, points[i:j + 1], points[j + 1], 0.2)
                   and self._line_clear(anchor, points[j + 1], 0.45)):
                j += 1
            route.append(points[j])
            anchor = points[j]
            i = j + 1
        return route

    def _carrot(self, lookahead: float | None = None) -> tuple[float, float]:
        """Point ``goal_lookahead_m`` along the remaining route (or the goal).

        The carrot is not allowed past a sharp corner (> 50 degrees) until the
        robot is within 0.5 m of it; pure pursuit would otherwise cut the
        corner towards the rack end, which the policy treats as a wall ahead.
        """
        if lookahead is None:
            lookahead = float(self.get_parameter('goal_lookahead_m').value)
        x_position, y_position, _ = self.pose
        previous = (x_position, y_position)
        remaining = lookahead
        route = self._route_ahead()
        for k, point in enumerate(route):
            segment = hypot(point[0] - previous[0], point[1] - previous[1])
            if segment >= remaining and segment > 1e-9:
                f = remaining / segment
                return (previous[0] + f * (point[0] - previous[0]),
                        previous[1] + f * (point[1] - previous[1]))
            if k + 1 < len(route) and hypot(point[0] - x_position, point[1] - y_position) > 0.5:
                incoming = atan2(point[1] - previous[1], point[0] - previous[0])
                outgoing = atan2(route[k + 1][1] - point[1], route[k + 1][0] - point[0])
                if abs(atan2(sin(outgoing - incoming), cos(outgoing - incoming))) > 0.87:
                    return point
            remaining -= segment
            previous = point
        return previous

    def _observation(self) -> tuple[np.ndarray, float]:
        x_position, y_position, yaw = self.pose
        carrot_x, carrot_y = self._carrot()
        delta_x = carrot_x - x_position
        delta_y = carrot_y - y_position
        goal_body = np.array([cos(yaw) * delta_x + sin(yaw) * delta_y,
                              -sin(yaw) * delta_x + cos(yaw) * delta_y], dtype=np.float32)
        trim = float(self.get_parameter('goal_bearing_trim_rad').value)
        if trim:
            goal_body = np.array([cos(trim) * goal_body[0] - sin(trim) * goal_body[1],
                                  sin(trim) * goal_body[0] + cos(trim) * goal_body[1]], dtype=np.float32)
        bins, target_angles = self._policy_scan(self.ranges)
        front = bins[np.abs(target_angles) <= 0.35]
        front_clearance = float(np.min(front)) if front.size else 0.0
        if self.previous_lidar_bins is None:
            lidar_delta = np.zeros(self.config.lidar_bins, dtype=np.float32)
        else:
            lidar_delta = bins - self.previous_lidar_bins
        self.previous_lidar_bins = bins.copy()

        # Preserve the exact original 41-value prefix so a transferred actor
        # can copy its old first-layer weights unchanged.  The 36 temporal
        # values are normalized by the same maximum range as the scan bins.
        base_state = np.concatenate((
            goal_body / self.config.lidar_max_range,
            bins / self.config.lidar_max_range,
            np.array([
                self.velocity[0] / self.config.max_linear_speed,
                self.velocity[1] / self.config.max_angular_speed,
            ], dtype=np.float32),
            np.array([self.battery], dtype=np.float32),
        ))
        state = np.concatenate((
            base_state,
            lidar_delta / self.config.lidar_max_range,
        )).astype(np.float32)
        if state.size != observation_size(self.config) or not np.isfinite(state).all():
            raise RuntimeError(f'Invalid policy observation with size {state.size}.')
        return state, front_clearance

    def _at_goal(self) -> bool:
        x_position, y_position, _yaw_value = self.pose
        return sqrt((self.goal.pose.position.x - x_position) ** 2 +
                    (self.goal.pose.position.y - y_position) ** 2) <= self.config.goal_tolerance

    def _fail_task(self, reason: str) -> None:
        self.get_logger().error(reason)
        self.goal = None
        self.waypoints = []
        self._stop()
        if self.active_task_id:
            self._publish_result(TaskResult.FAILED, reason)

    def _publish_result(self, outcome: int, message: str) -> None:
        result = TaskResult()
        result.task_id = self.active_task_id
        result.robot_id = self.robot_id
        result.outcome = outcome
        result.message = message
        result.stamp = self.get_clock().now().to_msg()
        self.result_publisher.publish(result)
        self.active_task_id = ''

    def _stop(self) -> None:
        self.command_publisher.publish(Twist())


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OnnxPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
