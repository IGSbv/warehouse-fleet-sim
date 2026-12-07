import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from .grid_map import WarehouseGridMap


class WarehouseMapServer(Node):
    def __init__(self):
        super().__init__('warehouse_map_server')
        self.grid = WarehouseGridMap()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(OccupancyGrid, '/warehouse/map', qos)
        self.publish_map()

    def publish_map(self):
        message = OccupancyGrid()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = 'warehouse'
        message.info.resolution = self.grid.spec.resolution
        message.info.width = self.grid.spec.width
        message.info.height = self.grid.spec.height
        message.info.origin.position.x = self.grid.spec.origin_x
        message.info.origin.position.y = self.grid.spec.origin_y
        message.info.origin.orientation.w = 1.0
        message.data = self.grid.occupancy_data()
        self.publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = WarehouseMapServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
