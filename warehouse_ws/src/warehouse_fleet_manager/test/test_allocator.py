import unittest

from warehouse_fleet_manager.allocator import (
    AllocationWeights,
    HungarianAllocator,
    ROBOT_IDLE,
    RobotSnapshot,
    TaskRecord,
)


class HungarianAllocatorTest(unittest.TestCase):
    def setUp(self):
        self.allocator = HungarianAllocator(AllocationWeights(distance=1.0, battery=0.25, priority=0.10))

    def test_assigns_nearest_available_robots(self):
        robots = [
            RobotSnapshot('robot_1', 100.0, ROBOT_IDLE, 0.0, 0.0),
            RobotSnapshot('robot_2', 100.0, ROBOT_IDLE, 10.0, 0.0),
        ]
        tasks = [
            TaskRecord('task_a', 0.5, 0.0, 1.0, 0.0, 50),
            TaskRecord('task_b', 9.5, 0.0, 8.0, 0.0, 50),
        ]
        assignments = {item.task_id: item.robot_id for item in self.allocator.allocate(robots, tasks)}
        self.assertEqual(assignments, {'task_a': 'robot_1', 'task_b': 'robot_2'})

    def test_excludes_low_battery_robot_selected_by_node_policy(self):
        robot = RobotSnapshot('robot_1', 10.0, ROBOT_IDLE, 0.0, 0.0, fresh=True)
        # The node's low-battery policy transitions this robot to CHARGING before allocation.
        robot.state = 4
        task = TaskRecord('task_a', 0.0, 0.0, 1.0, 0.0, 100)
        self.assertEqual(self.allocator.allocate([robot], [task]), [])

    def test_honors_explicit_robot_request(self):
        robots = [
            RobotSnapshot('robot_1', 100.0, ROBOT_IDLE, 0.0, 0.0),
            RobotSnapshot('robot_2', 100.0, ROBOT_IDLE, 10.0, 0.0),
        ]
        task = TaskRecord('task_a', 0.0, 0.0, 1.0, 0.0, 50, requested_robot_id='robot_2')
        assignments = self.allocator.allocate(robots, [task])
        self.assertEqual(assignments[0].robot_id, 'robot_2')


if __name__ == '__main__':
    unittest.main()
