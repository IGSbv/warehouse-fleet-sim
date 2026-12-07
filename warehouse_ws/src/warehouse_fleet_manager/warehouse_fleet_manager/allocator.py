"""Pure, testable task-allocation primitives used by the ROS 2 node."""

from dataclasses import dataclass
from math import hypot
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


TASK_PENDING = 0
TASK_ASSIGNED = 1
ROBOT_IDLE = 0
ROBOT_FAULT = 5
UNAVAILABLE_COST = 1.0e12


@dataclass(frozen=True)
class AllocationWeights:
    distance: float = 1.0
    battery: float = 0.25
    priority: float = 0.10


@dataclass
class RobotSnapshot:
    robot_id: str
    battery_percentage: float
    state: int
    x: float
    y: float
    current_task_id: str = ''
    fresh: bool = True

    @property
    def is_assignable(self) -> bool:
        return (
            self.fresh
            and self.state == ROBOT_IDLE
            and not self.current_task_id
            and self.battery_percentage >= 0.0
        )


@dataclass
class TaskRecord:
    task_id: str
    pickup_x: float
    pickup_y: float
    dropoff_x: float
    dropoff_y: float
    priority: int
    status: int = TASK_PENDING
    requested_robot_id: str = ''
    assigned_robot_id: str = ''


@dataclass(frozen=True)
class Assignment:
    task_id: str
    robot_id: str
    cost: float


class HungarianAllocator:
    """Kuhn-Munkres assignment with distance, battery, and priority costs."""

    def __init__(self, weights: AllocationWeights):
        self.weights = weights

    def cost(self, robot: RobotSnapshot, task: TaskRecord) -> float:
        distance = hypot(robot.x - task.pickup_x, robot.y - task.pickup_y)
        battery_penalty = 100.0 - min(100.0, max(0.0, robot.battery_percentage))
        # Higher uint8 priority means more urgent and therefore a smaller penalty.
        priority_penalty = 100.0 - min(100.0, max(0.0, float(task.priority)))
        return (
            self.weights.distance * distance
            + self.weights.battery * battery_penalty
            + self.weights.priority * priority_penalty
        )

    def allocate(
        self,
        robots: Iterable[RobotSnapshot],
        tasks: Iterable[TaskRecord],
    ) -> list[Assignment]:
        candidate_robots = [robot for robot in robots if robot.is_assignable]
        candidate_tasks = [task for task in tasks if task.status == TASK_PENDING]
        if not candidate_robots or not candidate_tasks:
            return []

        cost_matrix = np.full((len(candidate_robots), len(candidate_tasks)), UNAVAILABLE_COST)
        for robot_index, robot in enumerate(candidate_robots):
            for task_index, task in enumerate(candidate_tasks):
                if task.requested_robot_id and task.requested_robot_id != robot.robot_id:
                    continue
                cost_matrix[robot_index, task_index] = self.cost(robot, task)

        robot_indices, task_indices = linear_sum_assignment(cost_matrix)
        assignments = []
        for robot_index, task_index in zip(robot_indices, task_indices):
            cost = float(cost_matrix[robot_index, task_index])
            if cost >= UNAVAILABLE_COST:
                continue
            assignments.append(Assignment(
                task_id=candidate_tasks[task_index].task_id,
                robot_id=candidate_robots[robot_index].robot_id,
                cost=cost,
            ))
        return assignments


class GeneticAlgorithmAllocatorHook:
    """Extension point for a future batch genetic allocator.

    Override ``allocate`` in a project-specific implementation. Returning None
    retains deterministic Hungarian allocation as a safe fallback.
    """

    def allocate(
        self,
        _robots: Iterable[RobotSnapshot],
        _tasks: Iterable[TaskRecord],
    ) -> list[Assignment] | None:
        return None
