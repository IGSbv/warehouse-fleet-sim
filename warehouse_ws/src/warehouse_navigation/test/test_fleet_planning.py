"""Obstacle layer, parked peers and step-aside selection."""
import unittest

import numpy as np

from warehouse_navigation.dynamic_guard import DynamicGuard, ObstacleTracker
from warehouse_navigation.fleet_planning import ObstacleLayer, PlanningContext, cells_within
from warehouse_navigation.grid_map import WarehouseGridMap

ANGLES = np.linspace(-np.pi, np.pi, 360, endpoint=False)


def scan_with_box(pose, box, far=6.0):
    """Ray-cast a robot scan in an empty lane containing one axis-aligned box."""
    x, y, yaw = pose
    lx, ly = x + 0.12 * np.cos(yaw), y + 0.12 * np.sin(yaw)
    ranges = np.full(ANGLES.size, np.inf)
    xmin, xmax, ymin, ymax = box
    for i, a in enumerate(ANGLES):
        dx, dy = np.cos(yaw + a), np.sin(yaw + a)
        for r in np.arange(0.05, far, 0.02):
            px, py = lx + r * dx, ly + r * dy
            if xmin <= px <= xmax and ymin <= py <= ymax:
                ranges[i] = r
                break
    return ranges


class FleetPlanningTest(unittest.TestCase):
    def setUp(self):
        self.grid = WarehouseGridMap()

    def _layer_after(self, pose, ranges, seconds):
        tracker = ObstacleTracker()
        layer = ObstacleLayer(self.grid)
        t = 0.0
        while t <= seconds:
            tracker.update(t, pose, ranges, ANGLES)
            layer.update(t, pose, ranges, ANGLES, tracker.stationary_points(t, layer.min_still_s))
            t += 0.1
        return layer, tracker, t

    def test_still_pallet_enters_layer_and_blocks_route(self):
        pose = (-3.0, -4.45, 0.0)
        pallet = (-1.5, -0.7, -4.8, -4.1)          # 0.8 x 0.7 m in the south lane
        layer, _tracker, _t = self._layer_after(pose, scan_with_box(pose, pallet), 2.0)
        self.assertTrue(layer.occupied())
        context = PlanningContext(self.grid)
        context.layer = layer
        waypoints = [(x, -4.45) for x in np.arange(-2.75, 1.0, 0.25)]
        self.assertTrue(context.route_blocked(0.0, pose, waypoints, []))
        route = context.plan(0.0, pose, (1.0, -4.45), [])
        self.assertTrue(route)
        blocked = context.blocked(0.0, pose, [])
        self.assertFalse(any(cell in blocked for cell in route[3:]))

    def test_brief_detection_is_not_marked(self):
        pose = (-3.0, -4.45, 0.0)
        layer, _tracker, _t = self._layer_after(pose, scan_with_box(pose, (-1.5, -1.2, -4.6, -4.3)), 0.8)
        self.assertFalse(layer.occupied())

    def test_layer_clears_when_seen_through(self):
        pose = (-3.0, -4.45, 0.0)
        layer, tracker, t = self._layer_after(pose, scan_with_box(pose, (-1.5, -1.0, -4.7, -4.2)), 2.0)
        self.assertTrue(layer.occupied())
        empty = np.full(ANGLES.size, np.inf)
        for _ in range(3):
            t += 0.1
            tracker.update(t, pose, empty, ANGLES)
            layer.update(t, pose, empty, ANGLES, tracker.stationary_points(t, layer.min_still_s))
        self.assertFalse(layer.occupied())

    def test_guard_passes_flat_cart_beside_corridor_route(self):
        # East end corridor: cart against the wall, route 0.31 m from its face.
        guard = DynamicGuard()
        cart = (6.42, 6.92, -1.0, 0.0)
        # (The previous bounding-circle model stopped here: its circle bulges
        # ~0.2 m past the cart's flat face.)
        pose = (5.85, 0.2, -1.5708)
        path = [(5.85, y) for y in np.arange(-0.05, -2.6, -0.25)]
        t = 0.0
        while t <= 1.5:
            guard.on_scan(t, pose, scan_with_box(pose, cart), ANGLES)
            t += 0.1
        decision = guard.filter(t, pose, 0.30, 0.0, path)
        self.assertIn(decision.mode, ('go', 'slow'))

    def test_parked_peer_cells_are_blocked(self):
        context = PlanningContext(self.grid)
        blocked = context.blocked(0.0, (-5.0, -4.5, 0.0), [(-2.0, -4.5)])
        self.assertIn(self.grid.world_to_cell(-2.0, -4.5), blocked)
        self.assertNotIn(self.grid.world_to_cell(-5.0, -4.5), blocked)

    def test_step_aside_leaves_the_keep_out_area(self):
        context = PlanningContext(self.grid)
        pose = (0.0, -1.35, 0.0)                    # middle of the south-middle aisle
        keep_out = cells_within(self.grid, [(x, -1.35) for x in np.arange(-1.0, 1.01, 0.25)], 0.3)
        target = context.step_aside_cell(0.0, pose, keep_out, [])
        self.assertIsNotNone(target)
        self.assertNotIn(self.grid.world_to_cell(*target), keep_out)
        self.assertTrue(self.grid.is_free(self.grid.world_to_cell(*target)))


if __name__ == '__main__':
    unittest.main()
