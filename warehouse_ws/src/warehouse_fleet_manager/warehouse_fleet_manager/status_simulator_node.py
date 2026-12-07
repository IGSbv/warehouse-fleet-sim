"""Simulation-only bridge that publishes RobotStatus from a Gazebo robot namespace."""

from math import hypot

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node

from warehouse_interfaces.msg import RobotStatus, Task, TaskResult


ROBOT_IDLE = 0
ROBOT_ASSIGNED = 1
ROBOT_MOVING = 2
ROBOT_CHARGING = 4


class StatusSimulator(Node):
    def __init__(self) -> None:
        super().__init__('status_simulator')
        self.declare_parameter('robot_id', 'robot_1')
        self.declare_parameter('initial_battery_percentage', 100.0)
        self.declare_parameter('idle_drain_per_minute', 0.05)
        self.declare_parameter('active_drain_per_minute', 0.30)
        self.declare_parameter('charge_per_minute', 8.0)
        self.declare_parameter('publish_period_s', 0.5)

        self.robot_id = str(self.get_parameter('robot_id').value)
        self.battery_percentage = float(self.get_parameter('initial_battery_percentage').value)
        self.idle_drain_per_minute = float(self.get_parameter('idle_drain_per_minute').value)
        self.active_drain_per_minute = float(self.get_parameter('active_drain_per_minute').value)
        self.charge_per_minute = float(self.get_parameter('charge_per_minute').value)
        self.state = ROBOT_IDLE
        self.current_task_id = ''
        self.current_pose = PoseStamped()
        self.current_pose.header.frame_id = f'{self.robot_id}/odom'
        self.charging_goal: PoseStamped | None = None
        self.last_update_ns = self.get_clock().now().nanoseconds

        self.publisher = self.create_publisher(RobotStatus, 'status', 10)
        self.create_subscription(Odometry, 'odom', self._on_odom, 10)
        self.create_subscription(Task, 'assigned_task', self._on_assigned_task, 10)
        self.create_subscription(PoseStamped, 'charging_goal', self._on_charging_goal, 10)
        self.create_subscription(TaskResult, 'task_result', self._on_task_result, 10)
        period = float(self.get_parameter('publish_period_s').value)
        self.timer = self.create_timer(period, self._publish_status)

    def _on_odom(self, message: Odometry) -> None:
        self.current_pose.header = message.header
        self.current_pose.pose = message.pose.pose

    def _on_assigned_task(self, message: Task) -> None:
        self.current_task_id = message.task_id
        self.state = ROBOT_ASSIGNED

    def _on_charging_goal(self, message: PoseStamped) -> None:
        self.current_task_id = ''
        self.charging_goal = message
        self.state = ROBOT_MOVING

    def _on_task_result(self, message: TaskResult) -> None:
        if message.robot_id not in ('', self.robot_id):
            return
        if message.task_id == self.current_task_id:
            self.current_task_id = ''
            self.charging_goal = None
            self.state = ROBOT_IDLE if message.outcome == TaskResult.SUCCEEDED else 5

    def _publish_status(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        elapsed_s = max(0.0, (now_ns - self.last_update_ns) / 1.0e9)
        self.last_update_ns = now_ns
        if self.charging_goal is not None:
            here = self.current_pose.pose.position
            dock = self.charging_goal.pose.position
            if hypot(here.x - dock.x, here.y - dock.y) <= 0.30:
                self.state = ROBOT_CHARGING
        if self.state == ROBOT_CHARGING:
            self.battery_percentage = min(100.0, self.battery_percentage + self.charge_per_minute * elapsed_s / 60.0)
            if self.battery_percentage >= 100.0:
                self.state = ROBOT_IDLE
                self.charging_goal = None
        else:
            drain = self.idle_drain_per_minute if self.state == ROBOT_IDLE else self.active_drain_per_minute
            self.battery_percentage = max(0.0, self.battery_percentage - drain * elapsed_s / 60.0)

        message = RobotStatus()
        message.robot_id = self.robot_id
        message.battery_percentage = self.battery_percentage
        message.state = self.state
        message.current_task_id = self.current_task_id
        message.current_pose = self.current_pose
        self.publisher.publish(message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StatusSimulator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
