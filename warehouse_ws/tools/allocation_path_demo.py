#!/usr/bin/env python3
"""Run a visible, deterministic fleet allocation and A* path-planning demo.

The demo intentionally leaves AssignTask.robot_id blank: the response proves
which robot the fleet manager's Hungarian allocator selected.  It also records
each /<robot>/global_path update and the final TaskResult messages so this is
usable as both a live Gazebo demonstration and a lightweight integration test.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as NavPath
from rclpy.node import Node

from warehouse_interfaces.msg import RobotStatus, Task, TaskResult
from warehouse_interfaces.srv import AssignTask


@dataclass(frozen=True)
class DemoTask:
    task_id: str
    expected_robot_id: str
    pickup: tuple[float, float]
    dropoff: tuple[float, float]
    priority: int


def _load_scenario(path: Path) -> tuple[int, float, float, list[DemoTask]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    robot_count = int(payload["robot_count"])
    start_delay_s = float(payload.get("start_delay_s", 5.0))
    timeout_s = float(payload.get("timeout_s", 120.0))
    tasks = [
        DemoTask(
            task_id=str(task["task_id"]),
            expected_robot_id=str(task["expected_robot_id"]),
            pickup=tuple(float(value) for value in task["pickup"]),
            dropoff=tuple(float(value) for value in task["dropoff"]),
            priority=int(task["priority"]),
        )
        for task in payload["tasks"]
    ]
    if not tasks or len(tasks) > robot_count:
        raise ValueError("scenario requires between one and robot_count tasks")
    if len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("scenario task_id values must be unique")
    return robot_count, start_delay_s, timeout_s, tasks


class AllocationPathDemo(Node):
    def __init__(self, robot_count: int, start_delay_s: float, timeout_s: float, tasks: list[DemoTask]) -> None:
        super().__init__("allocation_path_demo")
        self.robot_ids = [f"robot_{index}" for index in range(1, robot_count + 1)]
        self.tasks = tasks
        self.start_delay_s = start_delay_s
        self.timeout_s = timeout_s
        self.service = self.create_client(AssignTask, "/fleet/assign_task")
        self.statuses: dict[str, RobotStatus] = {}
        self.assignment_responses: dict[str, str] = {}
        self.path_counts: dict[str, int] = {robot_id: 0 for robot_id in self.robot_ids}
        self.results: dict[str, TaskResult] = {}
        self.started_at: float | None = None
        self.dispatch_at: float | None = None
        self.dispatched = False
        self.finished = False

        for robot_id in self.robot_ids:
            self.create_subscription(RobotStatus, f"/{robot_id}/status",
                                     lambda message, rid=robot_id: self._on_status(rid, message), 10)
            self.create_subscription(NavPath, f"/{robot_id}/global_path",
                                     lambda message, rid=robot_id: self._on_path(rid, message), 10)
            self.create_subscription(TaskResult, f"/{robot_id}/task_result",
                                     lambda message, rid=robot_id: self._on_result(rid, message), 10)
        self.create_timer(0.25, self._tick)

    def _on_status(self, robot_id: str, message: RobotStatus) -> None:
        self.statuses[robot_id] = message

    def _on_path(self, robot_id: str, message: NavPath) -> None:
        self.path_counts[robot_id] += 1
        if not message.poses:
            self.get_logger().error(f"{robot_id}: planner published an empty path")
            return
        first = message.poses[0].pose.position
        last = message.poses[-1].pose.position
        self.get_logger().info(
            f"PATH {robot_id}: update={self.path_counts[robot_id]} waypoints={len(message.poses)} "
            f"start=({first.x:.2f}, {first.y:.2f}) goal=({last.x:.2f}, {last.y:.2f})")

    def _on_result(self, robot_id: str, message: TaskResult) -> None:
        if message.task_id not in {task.task_id for task in self.tasks} or message.task_id in self.results:
            return
        self.results[message.task_id] = message
        label = "SUCCEEDED" if message.outcome == TaskResult.SUCCEEDED else "FAILED"
        self.get_logger().info(f"RESULT {message.task_id}: {label} on {robot_id}; {message.message}")

    @staticmethod
    def _pose(x_position: float, y_position: float) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = "warehouse"
        pose.pose.position.x = x_position
        pose.pose.position.y = y_position
        pose.pose.orientation.w = 1.0
        return pose

    def _dispatch(self) -> None:
        self.dispatched = True
        self.started_at = monotonic()
        self.get_logger().info("Dispatching task batch with robot_id intentionally blank for Hungarian allocation.")
        for demo_task in self.tasks:
            request = AssignTask.Request()
            request.task = Task(
                task_id=demo_task.task_id,
                pickup_pose=self._pose(*demo_task.pickup),
                dropoff_pose=self._pose(*demo_task.dropoff),
                priority=demo_task.priority,
                status=0,  # PENDING; defined as a documented uint8 state in Task.msg.
            )
            request.robot_id = ""
            future = self.service.call_async(request)
            future.add_done_callback(lambda response, task=demo_task: self._on_assignment_response(task, response))

    def _on_assignment_response(self, demo_task: DemoTask, future) -> None:
        try:
            response = future.result()
        except Exception as error:  # noqa: BLE001 - report ROS service failures verbatim.
            self.get_logger().error(f"ASSIGNMENT {demo_task.task_id}: service error: {error}")
            self.assignment_responses[demo_task.task_id] = "<service-error>"
            return
        actual = response.assigned_robot_id or "<queued>"
        self.assignment_responses[demo_task.task_id] = actual
        verdict = "MATCH" if actual == demo_task.expected_robot_id else "MISMATCH"
        self.get_logger().info(
            f"ASSIGNMENT {demo_task.task_id}: expected={demo_task.expected_robot_id} actual={actual} "
            f"accepted={response.accepted} [{verdict}]")

    def _summarize(self, reason: str) -> None:
        if self.finished:
            return
        self.finished = True
        assignments_ok = all(
            self.assignment_responses.get(task.task_id) == task.expected_robot_id for task in self.tasks
        )
        paths_ok = all(self.path_counts[task.expected_robot_id] >= 1 for task in self.tasks)
        outcomes_ok = all(
            self.results.get(task.task_id) is not None and
            self.results[task.task_id].outcome == TaskResult.SUCCEEDED
            for task in self.tasks
        )
        status = "PASS" if assignments_ok and paths_ok and outcomes_ok else "INCOMPLETE"
        self.get_logger().info(
            f"DEMO {status}: {reason}; assignments={assignments_ok} paths={paths_ok} outcomes={outcomes_ok}")
        rclpy.shutdown()

    def _tick(self) -> None:
        if self.finished:
            return
        if not self.dispatched:
            if not self.service.service_is_ready():
                self.get_logger().info("Waiting for /fleet/assign_task service...", throttle_duration_sec=3.0)
                return
            if len(self.statuses) < len(self.robot_ids):
                self.get_logger().info(
                    f"Waiting for fresh robot status ({len(self.statuses)}/{len(self.robot_ids)})...",
                    throttle_duration_sec=3.0)
                return
            if self.dispatch_at is None:
                self.dispatch_at = monotonic() + self.start_delay_s
                self.get_logger().info(
                    f"Fleet ready. Demo starts in {self.start_delay_s:.0f}s; watch Gazebo for planned motion.")
                return
            if monotonic() >= self.dispatch_at:
                self._dispatch()
            return
        if len(self.results) == len(self.tasks):
            self._summarize("all task results received")
        elif self.started_at is not None and monotonic() - self.started_at > self.timeout_s:
            self._summarize(f"timed out after {self.timeout_s:.0f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario", type=Path,
        default=Path(__file__).with_name("scenarios") / "allocation_path_demo.yaml",
    )
    parsed = parser.parse_args()
    robot_count, start_delay_s, timeout_s, tasks = _load_scenario(parsed.scenario)
    rclpy.init()
    node = AllocationPathDemo(robot_count, start_delay_s, timeout_s, tasks)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().warning("Demo interrupted by user.")
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
