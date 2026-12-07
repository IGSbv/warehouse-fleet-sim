from __future__ import annotations

from math import atan2, cos, pi, sin, sqrt

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from warehouse_interfaces.msg import Task, TaskResult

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
        self.declare_parameter('max_linear_speed', 0.35)
        self.declare_parameter('max_angular_speed', 1.2)
        self.declare_parameter('waypoint_tolerance', 0.18)
        self.declare_parameter('stop_distance', 0.40)
        self.declare_parameter('slow_distance', 0.90)
        self.robot_id = str(self.get_parameter('robot_id').value)
        self.grid = WarehouseGridMap()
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
        self.create_timer(0.05, self._control_step)

    def _on_odom(self, message):
        had_pose = self.pose is not None
        position = message.pose.pose.position
        self.pose = (position.x, position.y, _yaw_from_quaternion(message.pose.pose.orientation))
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

    def _on_goal(self, message):
        self.dropoff_goal = None
        self._plan_to(message)

    def _on_task(self, task):
        self.active_task_id = task.task_id
        self.dropoff_goal = task.dropoff_pose
        self._plan_to(task.pickup_pose)

    def _on_permission(self, message):
        self.traffic_permitted = message.data

    def _plan_to(self, goal):
        if self.pose is None:
            self.goal = goal
            return
        self.goal = goal
        cells = self.grid.astar(self.grid.world_to_cell(self.pose[0], self.pose[1]),
                                self.grid.world_to_cell(goal.pose.position.x, goal.pose.position.y))
        self.waypoints = [self.grid.cell_to_world(cell) for cell in cells]
        self.waypoint_index = 0
        if not cells:
            self.get_logger().warning(f'{self.robot_id}: no A* path to goal.')
            self._publish_stop()
            return
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = f'{self.robot_id}/odom'
        for x_position, y_position in self.waypoints:
            waypoint = PoseStamped()
            waypoint.header = path.header
            waypoint.pose.position.x = x_position
            waypoint.pose.position.y = y_position
            waypoint.pose.orientation.w = 1.0
            path.poses.append(waypoint)
        self.path_publisher.publish(path)

    def _control_step(self):
        if self.pose is None or not self.waypoints or self.waypoint_index >= len(self.waypoints):
            self._publish_stop()
            return
        x_position, y_position, yaw = self.pose
        target_x, target_y = self.waypoints[self.waypoint_index]
        distance = sqrt((target_x - x_position) ** 2 + (target_y - y_position) ** 2)
        if distance < float(self.get_parameter('waypoint_tolerance').value):
            self.waypoint_index += 1
            if self.waypoint_index >= len(self.waypoints):
                if self.dropoff_goal is not None:
                    next_goal, self.dropoff_goal = self.dropoff_goal, None
                    self._plan_to(next_goal)
                else:
                    self._publish_stop()
                    self._publish_task_success()
                return
            return
        if not self.traffic_permitted:
            self._publish_stop()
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
        self.cmd_publisher.publish(command)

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
