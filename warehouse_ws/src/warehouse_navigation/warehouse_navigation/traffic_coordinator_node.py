import rclpy
from nav_msgs.msg import Path
from rclpy.node import Node
from std_msgs.msg import Bool

from .grid_map import WarehouseGridMap
from .traffic import TimeSpaceReservationTable


class TrafficCoordinator(Node):
    def __init__(self):
        super().__init__('traffic_coordinator')
        self.declare_parameter('robot_count', 5)
        self.declare_parameter('robot_prefix', 'robot')
        self.robot_ids = [f"{self.get_parameter('robot_prefix').value}_{index}"
                          for index in range(1, int(self.get_parameter('robot_count').value) + 1)]
        self.grid = WarehouseGridMap()
        # Controllers republish their remaining route every second, so a short
        # horizon (~3 m of cells) reserves only the space a robot will reach
        # before its next update.
        self.declare_parameter('horizon_steps', 12)
        self.table = TimeSpaceReservationTable(int(self.get_parameter('horizon_steps').value))
        self.paths: dict[str, list[tuple[int, int]]] = {}
        # ``publishers`` is a read-only property on rclpy.node.Node; keep this
        # collection under an application-specific name.
        self.traffic_publishers = {
            robot_id: self.create_publisher(Bool, f'/{robot_id}/traffic_permitted', 10)
            for robot_id in self.robot_ids
        }
        self.path_subscriptions = [self.create_subscription(
            Path, f'/{robot_id}/global_path', lambda path, rid=robot_id: self._on_path(rid, path), 10)
            for robot_id in self.robot_ids]
        self.create_timer(1.0, self._arbitrate)

    def _on_path(self, robot_id, path):
        cells = []
        for pose in path.poses:
            cell = self.grid.world_to_cell(pose.pose.position.x, pose.pose.position.y)
            if not cells or cells[-1] != cell:
                cells.append(cell)
        if cells:
            self.paths[robot_id] = cells
        else:
            # An empty path means the robot is parked: release its reservations.
            self.paths.pop(robot_id, None)
            self.traffic_publishers[robot_id].publish(Bool(data=True))

    def _arbitrate(self):
        decisions = self.table.arbitrate(self.paths)
        for robot_id, decision in decisions.items():
            message = Bool(data=decision.allowed)
            self.traffic_publishers[robot_id].publish(message)
            if not decision.allowed:
                self.get_logger().info(
                    f'{robot_id} yielding to {decision.conflict_with} '
                    f'(cell {decision.conflict_cell} at step {decision.conflict_step}).')


def main(args=None):
    rclpy.init(args=args)
    node = TrafficCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
