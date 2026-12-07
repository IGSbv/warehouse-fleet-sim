import unittest
from math import atan2, cos, hypot, pi, sin

import numpy as np

from warehouse_navigation.dynamic_guard import (
    LIDAR_OFFSET_X, Agent, DynamicGuard, ObstacleTracker, PeerState, peer_agents,
    remaining_path, robot_priority)
from warehouse_navigation.grid_map import STATIC_RECTANGLES, WarehouseGridMap

ANGLES = np.linspace(-pi, pi, 360, endpoint=False)


def _ray_box(ox, oy, dx, dy, box):
    xmin, xmax, ymin, ymax = box
    t0, t1 = 0.0, 1e9
    for o, d, lo, hi in ((ox, dx, xmin, xmax), (oy, dy, ymin, ymax)):
        if abs(d) < 1e-12:
            if not lo <= o <= hi:
                return None
            continue
        a, b = (lo - o) / d, (hi - o) / d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 if t0 <= t1 else None


def synthetic_scan(pose, circles=()):
    """Ray-cast the static warehouse plus moving circles from the laser."""
    x, y, yaw = pose
    lx, ly = x + LIDAR_OFFSET_X * cos(yaw), y + LIDAR_OFFSET_X * sin(yaw)
    ranges = np.full(ANGLES.shape, 12.0)
    for i, angle in enumerate(ANGLES):
        dx, dy = cos(yaw + angle), sin(yaw + angle)
        best = 12.0
        for box in STATIC_RECTANGLES:
            t = _ray_box(lx, ly, dx, dy, box)
            if t is not None and t > 0.0:
                best = min(best, t)
        for cx, cy, r in circles:
            ox, oy = lx - cx, ly - cy
            b = ox * dx + oy * dy
            disc = b * b - (ox * ox + oy * oy - r * r)
            if disc >= 0.0 and -b - disc ** 0.5 > 0.0:
                best = min(best, -b - disc ** 0.5)
        ranges[i] = best
    return ranges


class DynamicGuardTest(unittest.TestCase):
    def test_static_warehouse_produces_no_obstacles(self):
        tracker = ObstacleTracker()
        for pose in ((-4.875, -4.375, 0.0), (-5.875, -1.0, pi / 2), (2.0, -1.875, pi)):
            self.assertEqual(tracker.extract(pose, synthetic_scan(pose), ANGLES), [])

    def test_tracker_estimates_pedestrian_position_and_velocity(self):
        tracker = ObstacleTracker()
        pose = (-1.5, -4.375, 0.0)
        agents = []
        for k in range(8):
            t = 0.1 * k
            agents = tracker.update(t, pose, synthetic_scan(pose, [(0.0, -5.0 + 0.5 * t, 0.25)]), ANGLES)
        self.assertEqual(len(agents), 1)
        self.assertAlmostEqual(agents[0].x, 0.0, delta=0.12)
        self.assertAlmostEqual(agents[0].y, -5.0 + 0.5 * 0.7, delta=0.15)
        self.assertAlmostEqual(agents[0].vy, 0.5, delta=0.12)
        self.assertAlmostEqual(agents[0].vx, 0.0, delta=0.12)

    def test_pedestrian_crossing_ahead_stops_robot(self):
        guard = DynamicGuard()
        guard.obstacles = [Agent(0.0, -3.8, 0.0, -0.5, 0.25, ident='person')]
        path = [(x * 0.25, -4.375) for x in range(-3, 20)]
        decision = guard.filter(0.0, (-0.9, -4.375, 0.0), 0.35, 0.0, path)
        self.assertIn(decision.mode, ('stop', 'slow'))
        self.assertLess(decision.linear, 0.35)

    def test_pedestrian_walking_away_lets_robot_go(self):
        guard = DynamicGuard()
        guard.obstacles = [Agent(0.0, -3.4, 0.0, 0.5, 0.25, ident='person')]
        path = [(x * 0.25, -4.375) for x in range(-3, 20)]
        decision = guard.filter(0.0, (-0.9, -4.375, 0.0), 0.35, 0.0, path)
        self.assertEqual(decision.mode, 'go')
        self.assertEqual(decision.linear, 0.35)

    def test_pedestrian_passing_beside_lane_does_not_stop_robot(self):
        guard = DynamicGuard()
        # Head-on, 0.825 m off the robot's lane: predicted gap ~0.34 m.
        guard.obstacles = [Agent(2.0, -1.05, -0.35, 0.0, 0.25, ident='person')]
        path = [(x * 0.25, -1.875) for x in range(0, 30)]
        decision = guard.filter(0.0, (0.0, -1.875, 0.0), 0.35, 0.0, path)
        self.assertEqual(decision.mode, 'go')

    def test_obstacle_closing_from_behind_does_not_stop_robot(self):
        guard = DynamicGuard()
        guard.obstacles = [Agent(-1.0, 0.0, 0.6, 0.0, 0.25, ident='person')]
        path = [(x * 0.25, 0.0) for x in range(0, 30)]
        decision = guard.filter(0.0, (0.0, 0.0, 0.0), 0.35, 0.0, path)
        self.assertEqual(decision.mode, 'go')

    def test_stationary_robot_backs_away_from_approaching_person(self):
        guard = DynamicGuard()
        guard.obstacles = [Agent(1.2, 0.0, -0.5, 0.0, 0.25, ident='person')]
        decision = guard.filter(0.0, (0.0, 0.0, 0.0), 0.35, 0.0, [(2.0, 0.0)], rear_clearance=3.0)
        self.assertEqual(decision.mode, 'reverse')
        self.assertLess(decision.linear, 0.0)
        no_room = DynamicGuard()
        no_room.obstacles = guard.obstacles
        decision = no_room.filter(0.0, (0.0, 0.0, 0.0), 0.35, 0.0, [(2.0, 0.0)], rear_clearance=0.3)
        self.assertEqual(decision.mode, 'stop')

    def test_lower_priority_robot_yields_to_higher_priority_path(self):
        peers = {
            'robot_1': PeerState(0.0, 1.0, -pi / 2, 0.35, 0.0, [(0.0, 1.0), (0.0, -2.0)]),
        }
        guard = DynamicGuard()
        agents = peer_agents('robot_2', peers, 0.1)
        self.assertIsNotNone(agents[0].path)
        decision = guard.filter(0.1, (-0.9, 0.0, 0.0), 0.35, 0.0, [(x * 0.25, 0.0) for x in range(-3, 12)],
                                peers=agents)
        self.assertIn(decision.mode, ('stop', 'slow'))
        higher = peer_agents('robot_1', {'robot_2': PeerState(-0.9, 0.0, 0.0, 0.0, 0.0)}, 0.1)
        self.assertIsNone(higher[0].path)

    def test_remaining_path_and_priority_helpers(self):
        path = [(float(x), 0.0) for x in range(6)]
        self.assertEqual(remaining_path((2.4, 0.1), path)[0], (3.0, 0.0))
        self.assertLess(robot_priority('robot_2'), robot_priority('robot_10'))

    def test_clearance_weighted_astar_keeps_envelope_off_rack_faces(self):
        grid = WarehouseGridMap()
        cells = grid.astar(grid.world_to_cell(-5.0, -4.5), grid.world_to_cell(4.5, -1.35))
        from warehouse_navigation.grid_map import static_clearance
        through = [grid.cell_to_world(c) for c in cells[1:-1]]
        self.assertTrue(through)
        self.assertGreater(min(static_clearance(*p) for p in through), 0.45)
        blocked = grid.astar(grid.world_to_cell(-4.0, -4.5), grid.world_to_cell(-2.0, -4.5),
                             blocked={grid.world_to_cell(-3.0, -4.5)})
        self.assertNotIn(grid.world_to_cell(-3.0, -4.5), blocked)
        self.assertTrue(blocked)


if __name__ == '__main__':
    unittest.main()
