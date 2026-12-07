"""ROS 2 central fleet manager for task dispatch and battery charging diversion."""

from __future__ import annotations

from copy import deepcopy
from time import monotonic

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from warehouse_interfaces.msg import RobotStatus, Task, TaskResult
from warehouse_interfaces.srv import AssignTask

from .allocator import (
    AllocationWeights,
    GeneticAlgorithmAllocatorHook,
    HungarianAllocator,
    ROBOT_FAULT,
    ROBOT_IDLE,
    TASK_ASSIGNED,
    TASK_PENDING,
    RobotSnapshot,
    TaskRecord,
)


ROBOT_CHARGING = 4


class FleetManager(Node):
    def __init__(self) -> None:
        super().__init__('fleet_manager')
        self.declare_parameter('robot_count', 5)
        self.declare_parameter('robot_prefix', 'robot')
        self.declare_parameter('allocator_mode', 'hungarian')
        self.declare_parameter('allocation_period_s', 1.0)
        self.declare_parameter('status_timeout_s', 5.0)
        self.declare_parameter('low_battery_threshold', 20.0)
        self.declare_parameter('charging_release_threshold', 80.0)
        self.declare_parameter('distance_weight', 1.0)
        self.declare_parameter('battery_weight', 0.25)
        self.declare_parameter('priority_weight', 0.10)
        self.declare_parameter(
            'charging_dock_coordinates',
            [-5.5, -3.5, -5.5, -4.5, -5.5, 4.5],
        )

        self.robot_count = int(self.get_parameter('robot_count').value)
        self.robot_prefix = str(self.get_parameter('robot_prefix').value)
        self.status_timeout_s = float(self.get_parameter('status_timeout_s').value)
        self.low_battery_threshold = float(self.get_parameter('low_battery_threshold').value)
        self.charging_release_threshold = float(self.get_parameter('charging_release_threshold').value)
        if self.robot_count < 1:
            raise ValueError('robot_count must be positive.')
        if not 0.0 < self.low_battery_threshold < self.charging_release_threshold <= 100.0:
            raise ValueError('Battery thresholds must satisfy 0 < low < release <= 100.')

        dock_values = list(self.get_parameter('charging_dock_coordinates').value)
        if len(dock_values) < 2 or len(dock_values) % 2:
            raise ValueError('charging_dock_coordinates must contain x/y pairs.')
        self.charging_docks = list(zip(dock_values[::2], dock_values[1::2]))

        weights = AllocationWeights(
            distance=float(self.get_parameter('distance_weight').value),
            battery=float(self.get_parameter('battery_weight').value),
            priority=float(self.get_parameter('priority_weight').value),
        )
        self.hungarian_allocator = HungarianAllocator(weights)
        self.ga_allocator = GeneticAlgorithmAllocatorHook()
        self.allocator_mode = str(self.get_parameter('allocator_mode').value)
        self.robot_ids = [f'{self.robot_prefix}_{index}' for index in range(1, self.robot_count + 1)]
        self.robots: dict[str, RobotSnapshot] = {}
        self.status_updated_at: dict[str, float] = {}
        self.tasks: dict[str, TaskRecord] = {}
        self.task_messages: dict[str, Task] = {}
        self.dock_reservations: dict[int, str] = {}

        assignment_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.assignment_publishers = {
            robot_id: self.create_publisher(Task, f'/{robot_id}/assigned_task', assignment_qos)
            for robot_id in self.robot_ids
        }
        self.charging_goal_publishers = {
            robot_id: self.create_publisher(PoseStamped, f'/{robot_id}/charging_goal', assignment_qos)
            for robot_id in self.robot_ids
        }
        self.status_subscriptions = [
            self.create_subscription(
                RobotStatus,
                f'/{robot_id}/status',
                lambda message, expected_id=robot_id: self._on_status(expected_id, message),
                10,
            )
            for robot_id in self.robot_ids
        ]
        self.result_subscriptions = [
            self.create_subscription(
                TaskResult,
                f'/{robot_id}/task_result',
                lambda message, expected_id=robot_id: self._on_task_result(expected_id, message),
                10,
            )
            for robot_id in self.robot_ids
        ]
        self.assign_task_service = self.create_service(AssignTask, '/fleet/assign_task', self._on_assign_task)
        period = float(self.get_parameter('allocation_period_s').value)
        self.allocation_timer = self.create_timer(period, self._run_allocation_cycle)
        self.get_logger().info(
            f'Fleet manager ready for {self.robot_count} robots; allocator={self.allocator_mode}.')

    def _on_status(self, expected_id: str, message: RobotStatus) -> None:
        if message.robot_id and message.robot_id != expected_id:
            self.get_logger().warning(
                f'Ignoring mismatched status robot_id={message.robot_id!r} on /{expected_id}/status.')
            return
        pose = message.current_pose.pose.position
        self.robots[expected_id] = RobotSnapshot(
            robot_id=expected_id,
            battery_percentage=float(message.battery_percentage),
            state=int(message.state),
            x=float(pose.x),
            y=float(pose.y),
            current_task_id=message.current_task_id,
        )
        self.status_updated_at[expected_id] = monotonic()
        self._release_charging_dock_if_ready(expected_id)

    def _on_task_result(self, expected_id: str, message: TaskResult) -> None:
        if message.robot_id not in ('', expected_id):
            self.get_logger().warning(f'Ignoring task result from {message.robot_id!r} on {expected_id}.')
            return
        task = self.tasks.get(message.task_id)
        if task is None or task.assigned_robot_id != expected_id:
            self.get_logger().warning(f'Ignoring unknown or mismatched task result {message.task_id!r}.')
            return
        if task.status == 3:
            return
        if message.outcome == TaskResult.SUCCEEDED:
            task.status = 3
            robot = self.robots.get(expected_id)
            if robot is not None:
                robot.state = ROBOT_IDLE
                robot.current_task_id = ''
            self.get_logger().info(f'Task {task.task_id} completed by {expected_id}.')
        else:
            task.status = TASK_PENDING
            task.assigned_robot_id = ''
            self.get_logger().error(
                f'Task {task.task_id} failed on {expected_id}: {message.message}; requeued.')

    def _on_assign_task(self, request: AssignTask.Request, response: AssignTask.Response) -> AssignTask.Response:
        message = request.task
        if not message.task_id:
            response.accepted = False
            response.message = 'task_id must not be empty.'
            return response
        if message.task_id in self.tasks:
            response.accepted = False
            response.message = f'task_id {message.task_id!r} already exists.'
            return response
        if request.robot_id and request.robot_id not in self.robot_ids:
            response.accepted = False
            response.message = f'Unknown robot {request.robot_id!r}.'
            return response

        task = TaskRecord(
            task_id=message.task_id,
            pickup_x=float(message.pickup_pose.pose.position.x),
            pickup_y=float(message.pickup_pose.pose.position.y),
            dropoff_x=float(message.dropoff_pose.pose.position.x),
            dropoff_y=float(message.dropoff_pose.pose.position.y),
            priority=int(message.priority),
            status=TASK_PENDING,
            requested_robot_id=request.robot_id,
        )
        self.tasks[task.task_id] = task
        self.task_messages[task.task_id] = deepcopy(message)
        self._run_allocation_cycle()
        response.accepted = True
        response.assigned_robot_id = self.tasks[task.task_id].assigned_robot_id
        response.message = (
            'Task assigned.' if response.assigned_robot_id else
            'Task queued; waiting for a fresh, idle robot above the battery threshold.'
        )
        return response

    def _fresh_robots(self) -> list[RobotSnapshot]:
        now = monotonic()
        snapshots = []
        for robot_id, robot in self.robots.items():
            robot.fresh = now - self.status_updated_at.get(robot_id, 0.0) <= self.status_timeout_s
            snapshots.append(robot)
        return snapshots

    def _run_allocation_cycle(self) -> None:
        robots = self._fresh_robots()
        self._divert_low_battery_robots(robots)
        allocatable_robots = [
            robot for robot in robots
            if robot.battery_percentage >= self.low_battery_threshold
        ]
        pending_tasks = [task for task in self.tasks.values() if task.status == TASK_PENDING]
        if not pending_tasks:
            return

        assignments = []
        if self.allocator_mode == 'genetic_hook':
            assignments = self.ga_allocator.allocate(allocatable_robots, pending_tasks) or []
            if not assignments:
                self.get_logger().warning('GA hook returned no allocation; using Hungarian fallback.')
        elif self.allocator_mode != 'hungarian':
            self.get_logger().warning(
                f'Unknown allocator_mode={self.allocator_mode!r}; using Hungarian fallback.')

        if not assignments:
            assignments = self.hungarian_allocator.allocate(allocatable_robots, pending_tasks)
        for assignment in assignments:
            task = self.tasks[assignment.task_id]
            robot = self.robots[assignment.robot_id]
            task.status = TASK_ASSIGNED
            task.assigned_robot_id = assignment.robot_id
            robot.state = 1  # ASSIGNED
            robot.current_task_id = task.task_id
            outgoing_task = deepcopy(self.task_messages[task.task_id])
            outgoing_task.status = TASK_ASSIGNED
            self.assignment_publishers[assignment.robot_id].publish(outgoing_task)
            self.get_logger().info(
                f'Assigned task {task.task_id} to {assignment.robot_id}; cost={assignment.cost:.2f}.')

    def _divert_low_battery_robots(self, robots: list[RobotSnapshot]) -> None:
        for robot in robots:
            if not robot.fresh or robot.state == ROBOT_FAULT:
                continue
            if robot.battery_percentage >= self.low_battery_threshold:
                continue
            if robot.robot_id in self.dock_reservations.values():
                continue
            self._requeue_current_task(robot)
            dock_index = self._nearest_vacant_dock(robot)
            if dock_index is None:
                self.get_logger().warning(f'No vacant charging dock for low-battery robot {robot.robot_id}.')
                continue
            self.dock_reservations[dock_index] = robot.robot_id
            robot.state = ROBOT_CHARGING
            robot.current_task_id = ''
            self._publish_charging_goal(robot.robot_id, dock_index)
            self.get_logger().warning(
                f'{robot.robot_id} is below {self.low_battery_threshold:.1f}%; reserving dock {dock_index + 1}.')

    def _requeue_current_task(self, robot: RobotSnapshot) -> None:
        if not robot.current_task_id or robot.current_task_id not in self.tasks:
            return
        task = self.tasks[robot.current_task_id]
        if task.status == TASK_ASSIGNED:
            task.status = TASK_PENDING
            task.assigned_robot_id = ''
            self.get_logger().warning(f'Requeued task {task.task_id} due to low battery on {robot.robot_id}.')

    def _nearest_vacant_dock(self, robot: RobotSnapshot) -> int | None:
        vacant = [
            index for index in range(len(self.charging_docks))
            if index not in self.dock_reservations
        ]
        if not vacant:
            return None
        return min(
            vacant,
            key=lambda index: (robot.x - self.charging_docks[index][0]) ** 2
            + (robot.y - self.charging_docks[index][1]) ** 2,
        )

    def _publish_charging_goal(self, robot_id: str, dock_index: int) -> None:
        x_position, y_position = self.charging_docks[dock_index]
        goal = PoseStamped()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = f'{robot_id}/odom'
        goal.pose.position.x = float(x_position)
        goal.pose.position.y = float(y_position)
        goal.pose.orientation.w = 1.0
        self.charging_goal_publishers[robot_id].publish(goal)

    def _release_charging_dock_if_ready(self, robot_id: str) -> None:
        robot = self.robots.get(robot_id)
        if robot is None or robot.battery_percentage < self.charging_release_threshold:
            return
        for dock_index, reserved_robot_id in list(self.dock_reservations.items()):
            if reserved_robot_id == robot_id:
                del self.dock_reservations[dock_index]
                self.get_logger().info(f'Released charging dock {dock_index + 1} from {robot_id}.')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FleetManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
