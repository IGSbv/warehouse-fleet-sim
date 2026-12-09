from math import hypot
from time import monotonic

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool

from .grid_map import WarehouseGridMap
from .traffic import AvoidOrder, TimeSpaceReservationTable, dilate, standoffs

BODY_RADIUS = 0.40  # cells whose centre is this close to a robot are under its body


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
        self.declare_parameter('rate_hz', 2.0)
        # A robot told to give way is not told again for this long, and is
        # granted first while it steps aside.
        self.declare_parameter('avoid_cooldown_s', 8.0)
        rate = float(self.get_parameter('rate_hz').value)
        self.table = TimeSpaceReservationTable(
            int(self.get_parameter('horizon_steps').value),
            max_grant_hold=int(round(8.0 * rate)), max_wait_cycles=int(round(10.0 * rate)))
        self.paths: dict[str, list[tuple[int, int]]] = {}
        self.poses: dict[str, tuple[float, float, float]] = {}
        self.last_avoid: dict[str, float] = {}
        self.still_since: dict[str, float] = {}
        # (victim, blocker) -> times the victim was ordered to give way; when a
        # standoff survives two orders the other robot gives way instead
        # (measurement attempt 7: the victim's only spot was past the blocker).
        self.order_history: dict[tuple[str, str], list[float]] = {}
        self.last_log: dict[tuple[str, str], float] = {}
        # ``publishers`` is a read-only property on rclpy.node.Node; keep this
        # collection under an application-specific name.
        self.traffic_publishers = {
            robot_id: self.create_publisher(Bool, f'/{robot_id}/traffic_permitted', 10)
            for robot_id in self.robot_ids
        }
        self.avoid_publishers = {
            robot_id: self.create_publisher(Path, f'/{robot_id}/traffic_avoid', 10)
            for robot_id in self.robot_ids
        }
        for robot_id in self.robot_ids:
            self.create_subscription(Path, f'/{robot_id}/global_path',
                                     lambda path, rid=robot_id: self._on_path(rid, path), 10)
            self.create_subscription(Odometry, f'/{robot_id}/odom',
                                     lambda odom, rid=robot_id: self._on_odom(rid, odom),
                                     qos_profile_sensor_data)
        self.create_timer(1.0 / rate, self._arbitrate)

    def _on_odom(self, robot_id, odom):
        position = odom.pose.pose.position
        now = monotonic()
        self.poses[robot_id] = (position.x, position.y, now)
        moving = abs(odom.twist.twist.linear.x) > 0.03 or abs(odom.twist.twist.angular.z) > 0.15
        if moving or robot_id not in self.paths:
            self.still_since.pop(robot_id, None)
        else:
            self.still_since.setdefault(robot_id, now)

    def _on_path(self, robot_id, path):
        cells = []
        for pose in path.poses:
            cell = self.grid.world_to_cell(pose.pose.position.x, pose.pose.position.y)
            if not cells or cells[-1] != cell:
                cells.append(cell)
        if cells:
            self.paths[robot_id] = cells
        else:
            # An empty path means the robot is parked: it keeps no route, but
            # its body still occupies cells (see ``_bodies``).
            self.paths.pop(robot_id, None)

    def _bodies(self, now):
        bodies = {}
        for robot_id, (x, y, stamp) in self.poses.items():
            if now - stamp > 2.0:
                continue
            cx, cy = self.grid.world_to_cell(x, y)
            bodies[robot_id] = frozenset(
                (cx + dx, cy + dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)
                if hypot(*(a - b for a, b in zip(self.grid.cell_to_world((cx + dx, cy + dy)), (x, y))))
                <= BODY_RADIUS)
        return bodies

    def _arbitrate(self):
        now = monotonic()
        bodies = self._bodies(now)
        parked = [r for r in bodies if r not in self.paths]
        cooldown = float(self.get_parameter('avoid_cooldown_s').value)
        boosted = [r for r, t in self.last_avoid.items() if now - t < cooldown and r in self.paths]
        decisions = self.table.arbitrate(self.paths, bodies, parked, boosted)
        for robot_id in self.robot_ids:
            decision = decisions.get(robot_id)
            allowed = True if decision is None else decision.allowed
            self.traffic_publishers[robot_id].publish(Bool(data=allowed))
            if decision is not None and not decision.allowed:
                key = (robot_id, decision.conflict_with)
                if now - self.last_log.get(key, -1e9) >= 2.0:
                    self.last_log[key] = now
                    kind = 'body of' if decision.body_conflict else 'route of'
                    self.get_logger().info(
                        f'{robot_id} yielding to {decision.conflict_with} '
                        f'(cell {decision.conflict_cell} at step {decision.conflict_step}, {kind}).')
        positions = {r: (x, y) for r, (x, y, _stamp) in self.poses.items() if r in bodies}
        still_for = {r: now - t for r, t in self.still_since.items()}
        orders = self.table.deadlocks(decisions, self.paths, bodies, parked)
        ordered = {o.robot_id for o in orders}
        orders += [o for o in standoffs(self.paths, bodies, positions, still_for) if o.robot_id not in ordered]
        for order in orders:
            if len(order.blockers) == 1:
                other = order.blockers[0]
                sent = [t for t in self.order_history.get((order.robot_id, other), []) if now - t < 60.0]
                if len(sent) >= 2 and other in self.paths:
                    self.order_history.pop((order.robot_id, other), None)
                    order = AvoidOrder(other, frozenset(dilate(bodies.get(order.robot_id, ()), 2)
                                                        | dilate(self.paths.get(order.robot_id, [])[:8], 1)),
                                       order.reason + f' (swapped: {order.robot_id} could not get clear)',
                                       (order.robot_id,))
            if now - self.last_avoid.get(order.robot_id, -1e9) < cooldown:
                continue
            if len(order.blockers) == 1:
                key = (order.robot_id, order.blockers[0])
                self.order_history[key] = [t for t in self.order_history.get(key, []) if now - t < 60.0] + [now]
            self.last_avoid[order.robot_id] = now
            message = Path()
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id = 'map'
            for cell in sorted(order.avoid_cells):
                if not self.grid.in_bounds(cell):
                    continue
                pose = PoseStamped()
                pose.header = message.header
                pose.pose.position.x, pose.pose.position.y = self.grid.cell_to_world(cell)
                pose.pose.orientation.w = 1.0
                message.poses.append(pose)
            self.avoid_publishers[order.robot_id].publish(message)
            self.get_logger().info(
                f'AVOID {order.robot_id}: {order.reason}; keep out of {len(message.poses)} cells '
                f'(giving way to {", ".join(order.blockers)}).')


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
