from __future__ import annotations

from math import atan2, cos, hypot, pi, sin, sqrt
from time import monotonic

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from warehouse_interfaces.msg import Task, TaskResult

from .dynamic_guard import DynamicGuard, PeerState, peer_agents, rear_clearance
from .fleet_planning import PlanningContext, crowd_cells, parked_peer_positions, parking_spot
from .grid_map import WarehouseGridMap


def _yaw_from_quaternion(quaternion) -> float:
    return atan2(2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
                 1.0 - 2.0 * (quaternion.y ** 2 + quaternion.z ** 2))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class NavigationController(Node):
    def __init__(self):
        super().__init__('navigation_controller')
        self.declare_parameter('robot_id', 'robot_1')
        self.declare_parameter('max_linear_speed', 0.50)
        self.declare_parameter('max_angular_speed', 1.2)
        self.declare_parameter('waypoint_tolerance', 0.18)
        self.declare_parameter('stop_distance', 0.40)
        self.declare_parameter('slow_distance', 0.90)
        # Predictive dynamic-obstacle guard (people and fleet peers).
        self.declare_parameter('enable_dynamic_guard', True)
        self.declare_parameter('robot_count', 1)
        self.declare_parameter('robot_prefix', 'robot')
        self.declare_parameter('blocked_replan_s', 6.0)
        # After a task the robot drives to a parking spot by the nearest end
        # wall (same x as its spawn bay) instead of standing in a lane.
        self.declare_parameter('park_after_task', True)
        self.declare_parameter('parking_y', 5.375)
        # Seconds to wait at a step-aside spot before resuming the route.
        self.declare_parameter('step_aside_hold_s', 5.0)
        self.robot_id = str(self.get_parameter('robot_id').value)
        self.guard_enabled = bool(self.get_parameter('enable_dynamic_guard').value)
        self.guard = DynamicGuard()
        self.peers: dict[str, PeerState] = {}
        self.speed = 0.0
        self.scan_ranges: np.ndarray | None = None
        self.scan_angles: np.ndarray | None = None
        self._last_replan_at = -1e9
        self._last_guard_log_at = -1e9
        self.grid = WarehouseGridMap()
        self.planning = PlanningContext(self.grid)
        self.home: tuple[float, float] | None = None
        self.evade: dict | None = None
        self._last_avoid_at = -1e9
        self._last_layer_replan_at = -1e9
        self.pose: tuple[float, float, float] | None = None
        self.goal: PoseStamped | None = None
        self.dropoff_goal: PoseStamped | None = None
        self.active_task_id = ''
        self.waypoints: list[tuple[float, float]] = []
        self.waypoint_index = 0
        self.forward_clearance = float('inf')
        self.traffic_permitted = True
        self.cmd_publisher = self.create_publisher(Twist, 'cmd_vel', 10)
        self.path_publisher = self.create_publisher(Path, 'global_path', 10)
        self.result_publisher = self.create_publisher(TaskResult, 'task_result', 10)
        self.create_subscription(Odometry, 'odom', self._on_odom, 10)
        self.create_subscription(LaserScan, 'scan', self._on_scan, 10)
        self.create_subscription(PoseStamped, 'navigation_goal', self._on_goal, 10)
        self.create_subscription(PoseStamped, 'charging_goal', self._on_goal, 10)
        self.create_subscription(Task, 'assigned_task', self._on_task, 10)
        self.create_subscription(Bool, 'traffic_permitted', self._on_permission, 10)
        self.create_subscription(Path, 'traffic_avoid', self._on_avoid, 10)
        prefix = str(self.get_parameter('robot_prefix').value)
        for index in range(1, int(self.get_parameter('robot_count').value) + 1):
            peer_id = f'{prefix}_{index}'
            if peer_id == self.robot_id:
                continue
            self.peers[peer_id] = PeerState()
            self.create_subscription(Odometry, f'/{peer_id}/odom',
                                     lambda m, pid=peer_id: self._on_peer_odom(pid, m),
                                     qos_profile_sensor_data)
            self.create_subscription(Path, f'/{peer_id}/global_path',
                                     lambda m, pid=peer_id: self._on_peer_path(pid, m), 10)
        self.create_timer(0.05, self._control_step)
        # Republish the *remaining* route so the traffic coordinator and fleet
        # peers reason about where this robot still has to go.
        self.create_timer(1.0, self._publish_remaining_path)

    def _on_peer_odom(self, peer_id, message):
        state = self.peers[peer_id]
        position = message.pose.pose.position
        state.x, state.y = position.x, position.y
        state.yaw = _yaw_from_quaternion(message.pose.pose.orientation)
        state.speed = message.twist.twist.linear.x
        state.stamp = monotonic()

    def _on_peer_path(self, peer_id, message):
        self.peers[peer_id].path = [(pose.pose.position.x, pose.pose.position.y) for pose in message.poses]

    def _on_odom(self, message):
        had_pose = self.pose is not None
        position = message.pose.pose.position
        self.pose = (position.x, position.y, _yaw_from_quaternion(message.pose.pose.orientation))
        self.speed = message.twist.twist.linear.x
        if self.home is None:
            parking_y = float(self.get_parameter('parking_y').value)
            self.home = parking_spot(self.robot_id, (position.x, position.y), parking_y)
        # Fleet assignment can arrive while Gazebo is still bringing up odometry.
        # Plan as soon as the first pose establishes the map-frame start cell.
        if not had_pose and self.goal is not None and not self.waypoints:
            self._plan_to(self.goal)

    def _on_scan(self, message):
        clearance = float('inf')
        for index, distance in enumerate(message.ranges):
            if distance != distance or distance < message.range_min or distance > message.range_max:
                continue
            angle = message.angle_min + index * message.angle_increment
            if abs(angle) <= 0.45:
                clearance = min(clearance, distance)
        self.forward_clearance = clearance
        ranges = np.asarray(message.ranges, dtype=np.float64)
        ranges[~np.isfinite(ranges) | (ranges < message.range_min) | (ranges > message.range_max)] = np.inf
        self.scan_ranges = ranges
        self.scan_angles = message.angle_min + np.arange(ranges.size) * message.angle_increment
        if self.guard_enabled and self.pose is not None:
            now = monotonic()
            peers = [(p.x, p.y) for p in self.peers.values() if now - p.stamp <= 1.0]
            self.guard.on_scan(now, self.pose, ranges, self.scan_angles, peers)
            self.planning.layer.update(now, self.pose, ranges, self.scan_angles,
                                      self.guard.tracker.stationary_points(now, self.planning.layer.min_still_s))

    def _on_goal(self, message):
        self.dropoff_goal = None
        self.evade = None
        self._plan_to(message)

    def _on_task(self, task):
        self.active_task_id = task.task_id
        self.dropoff_goal = task.dropoff_pose
        self.evade = None
        self._plan_to(task.pickup_pose)

    def _parked_peers(self, now):
        return parked_peer_positions(self.peers, now)

    def _on_avoid(self, message):
        """Traffic coordinator: route around these cells, or step aside."""
        if self.pose is None:
            return
        now = monotonic()
        cells = {self.grid.world_to_cell(p.pose.position.x, p.pose.position.y) for p in message.poses}
        self.planning.set_avoid(cells, now)
        resume = self.evade['resume'] if self.evade else self.goal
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
                self._adopt_route(route)
                self.get_logger().info(f'{self.robot_id}: traffic avoid: rerouted around {len(cells)} cells '
                                       f'({len(route)} waypoints).')
                return
        target = self.planning.step_aside_cell(now, self.pose, cells, self._parked_peers(now),
                                               crowd=crowd_cells(self.grid, self.peers, now))
        if target is None:
            self.get_logger().warning(f'{self.robot_id}: traffic avoid: no route and no free spot to step aside.')
            return
        start = self.grid.world_to_cell(self.pose[0], self.pose[1])
        blocked = self.planning.blocked(now, self.pose, self._parked_peers(now)) - cells
        route = self.grid.astar(start, self.grid.world_to_cell(*target), blocked)
        if not route:
            return
        self.evade = {'resume': resume, 'target': target, 'hold_until': None}
        self._adopt_route(route)
        self.get_logger().info(f'{self.robot_id}: traffic avoid: stepping aside to '
                               f'({target[0]:.2f}, {target[1]:.2f}) to let others pass.')

    def _adopt_route(self, cells):
        self.waypoints = [self.grid.cell_to_world(cell) for cell in cells]
        self.waypoint_index = 0
        self._publish_path(self.waypoints)

    def _go_home(self):
        if (not bool(self.get_parameter('park_after_task').value) or self.home is None or self.pose is None
                or hypot(self.home[0] - self.pose[0], self.home[1] - self.pose[1]) < 0.3):
            return
        goal = PoseStamped()
        goal.header.frame_id = f'{self.robot_id}/odom'
        goal.pose.position.x, goal.pose.position.y = self.home
        goal.pose.orientation.w = 1.0
        self._plan_to(goal)

    def _on_permission(self, message):
        self.traffic_permitted = message.data

    def _detour_limit(self, stalled_s):
        """Max route length (cells) worth taking to get round a blocker.

        Temporary blockers (people, robots) usually clear, so a replan may not
        send the robot on a long loop that brings it back to the same spot
        (observed: a 25 m loop repeated six times around a person walking an
        aisle).  After a long stall any detour is accepted.
        """
        if stalled_s >= 20.0:
            return None
        remaining = max(0, len(self.waypoints) - self.waypoint_index)
        return int(1.5 * remaining + 8.0 / self.grid.spec.resolution)

    def _plan_to(self, goal, blocked=(), keep_on_failure=False, max_cells=None):
        if self.pose is None:
            self.goal = goal
            return
        self.goal = goal
        now = monotonic()
        goal_xy = (goal.pose.position.x, goal.pose.position.y)
        cells = self.planning.plan(now, self.pose, goal_xy, self._parked_peers(now), blocked)
        if not cells and not keep_on_failure:
            # Dynamic obstacles may close every route for now: fall back to
            # the static map and let the guard and coordinator handle it.
            cells = self.grid.astar(self.grid.world_to_cell(self.pose[0], self.pose[1]),
                                    self.grid.world_to_cell(*goal_xy), blocked)
        if not cells and keep_on_failure:
            return False
        if cells and max_cells is not None and len(cells) > max_cells and self.waypoints:
            self.get_logger().info(f'{self.robot_id}: detour of {len(cells)} cells too long '
                                   f'(limit {max_cells}); waiting instead.')
            return False
        self.waypoints = [self.grid.cell_to_world(cell) for cell in cells]
        self.waypoint_index = 0
        if not cells:
            self.get_logger().warning(f'{self.robot_id}: no A* path to goal.')
            self._publish_stop()
            return
        self._publish_path(self.waypoints)
        return True

    def _publish_remaining_path(self):
        if self.pose is None:
            return
        now = monotonic()
        if (self.waypoints and self.waypoint_index < len(self.waypoints) and self.evade is None
                and self.goal is not None and now - self._last_layer_replan_at > 2.0
                and self.planning.route_blocked(now, self.pose, self.waypoints[self.waypoint_index:],
                                               self._parked_peers(now))):
            self._last_layer_replan_at = now
            before = len(self.waypoints) - self.waypoint_index
            stalled = self.guard.last_decision.stopped_for_s if self.guard.last_decision else 0.0
            if self._plan_to(self.goal, keep_on_failure=True, max_cells=self._detour_limit(stalled)):
                self.get_logger().info(f'{self.robot_id}: replanned around obstacle seen by LiDAR '
                                       f'({before} -> {len(self.waypoints) - self.waypoint_index} waypoints).')
        if self.waypoints and self.waypoint_index < len(self.waypoints):
            self._publish_path([(self.pose[0], self.pose[1])] + self.waypoints[self.waypoint_index:])
        else:
            # Parked: an empty path releases this robot's reservations.
            self._publish_path([])

    def _publish_path(self, points):
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = f'{self.robot_id}/odom'
        for x_position, y_position in points:
            waypoint = PoseStamped()
            waypoint.header = path.header
            waypoint.pose.position.x = x_position
            waypoint.pose.position.y = y_position
            waypoint.pose.orientation.w = 1.0
            path.poses.append(waypoint)
        self.path_publisher.publish(path)

    def _hold_aside(self):
        """At the step-aside spot: wait, then resume the interrupted route."""
        now = monotonic()
        if self.evade['hold_until'] is None:
            self.evade['hold_until'] = now + float(self.get_parameter('step_aside_hold_s').value)
        if now < self.evade['hold_until']:
            return
        resume, self.evade = self.evade['resume'], None
        if resume is not None:
            self._plan_to(resume)
            self.get_logger().info(f'{self.robot_id}: resuming route after stepping aside.')
        else:
            self.waypoints, self.waypoint_index = [], 0
            self._go_home()

    def _control_step(self):
        if (self.evade is not None and self.evade['hold_until'] is not None
                and self.waypoint_index >= len(self.waypoints)):
            self._publish_guarded(Twist())
            self._hold_aside()
            return
        if self.pose is None or not self.waypoints or self.waypoint_index >= len(self.waypoints):
            self._publish_guarded(Twist())
            return
        x_position, y_position, yaw = self.pose
        target_x, target_y = self.waypoints[self.waypoint_index]
        distance = sqrt((target_x - x_position) ** 2 + (target_y - y_position) ** 2)
        if distance < float(self.get_parameter('waypoint_tolerance').value):
            self.waypoint_index += 1
            if self.waypoint_index >= len(self.waypoints):
                if self.evade is not None:
                    self._hold_aside()
                    return
                if self.dropoff_goal is not None:
                    next_goal, self.dropoff_goal = self.dropoff_goal, None
                    self._plan_to(next_goal)
                else:
                    self._publish_stop()
                    had_task = bool(self.active_task_id)
                    self._publish_task_success()
                    if had_task:
                        self._go_home()
                return
            return
        if not self.traffic_permitted:
            self._publish_guarded(Twist())
            return
        heading_error = atan2(sin(atan2(target_y - y_position, target_x - x_position) - yaw),
                              cos(atan2(target_y - y_position, target_x - x_position) - yaw))
        slowdown_distance = float(self.get_parameter('slow_distance').value)
        stop_distance = float(self.get_parameter('stop_distance').value)
        obstacle_scale = _clamp((self.forward_clearance - stop_distance) / (slowdown_distance - stop_distance), 0.0, 1.0)
        turn_scale = _clamp(1.0 - abs(heading_error) / (pi / 2.0), 0.0, 1.0)
        command = Twist()
        command.angular.z = _clamp(2.0 * heading_error,
                                   -float(self.get_parameter('max_angular_speed').value),
                                   float(self.get_parameter('max_angular_speed').value))
        # A close return forbids forward travel, but does not forbid a
        # deliberate in-place turn that can orient the robot into an open
        # aisle.  This prevents a parked neighbour from deadlocking it.
        if self.forward_clearance > stop_distance:
            command.linear.x = (
                float(self.get_parameter('max_linear_speed').value)
                * obstacle_scale * turn_scale
            )
        self._publish_guarded(command)

    def _publish_guarded(self, command):
        """Filter a command through the predictive dynamic guard."""
        if not self.guard_enabled or self.pose is None or self.scan_ranges is None:
            self.cmd_publisher.publish(command)
            return
        now = monotonic()
        path_ahead = self.waypoints[self.waypoint_index:] if self.waypoints else []
        decision = self.guard.filter(
            now, self.pose, command.linear.x, command.angular.z, path_ahead,
            peer_agents(self.robot_id, self.peers, now),
            rear_clearance(self.scan_ranges, self.scan_angles))
        command.linear.x, command.angular.z = decision.linear, decision.angular
        self.cmd_publisher.publish(command)
        if decision.mode != 'go' and now - self._last_guard_log_at > 2.0:
            target = (self.waypoints[self.waypoint_index] if self.waypoints and
                      self.waypoint_index < len(self.waypoints) else None)
            self.get_logger().info(
                f'{self.robot_id}: dynamic guard {decision.mode}: {decision.reason} '
                f'pose=({self.pose[0]:.2f},{self.pose[1]:.2f},{self.pose[2]:.2f}) '
                f'target={target and (round(target[0], 2), round(target[1], 2))} '
                f'remaining={len(path_ahead)} blockers={[(round(x, 2), round(y, 2)) for x, y in decision.blockers]}')
            self._last_guard_log_at = now
        self._replan_if_blocked(decision, now)

    def _replan_if_blocked(self, decision, now):
        """Route around a stalled obstacle after waiting for it to clear."""
        if (decision.mode not in ('stop', 'turn') or not decision.blockers or self.goal is None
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
        before = len(self.waypoints) - self.waypoint_index
        if self._plan_to(self.goal, blocked, keep_on_failure=True,
                         max_cells=self._detour_limit(decision.stopped_for_s)):
            self.get_logger().info(
                f'{self.robot_id}: blocked for {decision.stopped_for_s:.1f}s; replanned around '
                f'{len(decision.blockers)} stationary obstacle(s) ({before} -> {len(self.waypoints)} waypoints).')

    def _publish_stop(self):
        self.cmd_publisher.publish(Twist())

    def _publish_task_success(self):
        if not self.active_task_id:
            return
        result = TaskResult()
        result.task_id = self.active_task_id
        result.robot_id = self.robot_id
        result.outcome = TaskResult.SUCCEEDED
        result.message = 'Pickup and drop-off goals reached.'
        result.stamp = self.get_clock().now().to_msg()
        self.result_publisher.publish(result)
        self.get_logger().info(f'{self.robot_id}: completed task {self.active_task_id}.')
        self.active_task_id = ''


def main(args=None):
    rclpy.init(args=args)
    node = NavigationController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
