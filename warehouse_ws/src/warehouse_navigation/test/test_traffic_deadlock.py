"""Coordinator deadlock handling: bodies of waiting robots, cycles, parked robots."""
import unittest

from warehouse_navigation.traffic import TimeSpaceReservationTable, dilate, standoffs


def body(x, y):
    return dilate([(x, y)], 1)


def row(x0, x1, y):
    step = 1 if x1 >= x0 else -1
    return [(x, y) for x in range(x0, x1 + step, step)]


class TrafficDeadlockTest(unittest.TestCase):
    def test_route_through_parked_robot_is_refused_and_rerouted(self):
        table = TimeSpaceReservationTable(horizon_steps=12)
        paths = {'robot_1': row(0, 10, 5)}
        bodies = {'robot_1': body(0, 5), 'robot_2': body(5, 5)}
        decisions = table.arbitrate(paths, bodies, parked=['robot_2'])
        self.assertFalse(decisions['robot_1'].allowed)
        self.assertTrue(decisions['robot_1'].body_conflict)
        orders = table.deadlocks(decisions, paths, bodies, parked=['robot_2'])
        self.assertEqual([o.robot_id for o in orders], ['robot_1'])
        self.assertIn((5, 5), orders[0].avoid_cells)

    def test_parked_robot_on_goal_is_asked_to_move(self):
        table = TimeSpaceReservationTable(horizon_steps=12)
        paths = {'robot_1': row(0, 5, 5)}
        bodies = {'robot_1': body(0, 5), 'robot_3': body(5, 5)}
        decisions = table.arbitrate(paths, bodies, parked=['robot_3'])
        orders = table.deadlocks(decisions, paths, bodies, parked=['robot_3'])
        self.assertEqual([o.robot_id for o in orders], ['robot_3'])

    def test_face_to_face_is_a_cycle_and_lower_priority_gives_way(self):
        table = TimeSpaceReservationTable(horizon_steps=12)
        paths = {'robot_1': row(2, 12, 5), 'robot_2': row(8, 0, 5)}
        bodies = {'robot_1': body(2, 5), 'robot_2': body(8, 5)}
        decisions = table.arbitrate(paths, bodies)
        # Neither may drive through the other: robot_2 is refused by the
        # reservation and robot_1 by robot_2's (now stationary) body.
        self.assertFalse(decisions['robot_1'].allowed)
        self.assertFalse(decisions['robot_2'].allowed)
        orders = table.deadlocks(decisions, paths, bodies)
        self.assertEqual([o.robot_id for o in orders], ['robot_2'])
        self.assertIn((2, 5), orders[0].avoid_cells)
        self.assertIn((5, 5), orders[0].avoid_cells)

    def test_following_robot_is_not_blocked_by_moving_leader(self):
        table = TimeSpaceReservationTable(horizon_steps=12)
        paths = {'robot_1': row(4, 15, 5), 'robot_2': row(1, 12, 5)}
        bodies = {'robot_1': body(4, 5), 'robot_2': body(1, 5)}
        decisions = table.arbitrate(paths, bodies)
        self.assertTrue(decisions['robot_1'].allowed)
        self.assertTrue(decisions['robot_2'].allowed)
        self.assertEqual(table.deadlocks(decisions, paths, bodies), [])

    def test_passing_in_separate_lanes_is_allowed(self):
        table = TimeSpaceReservationTable(horizon_steps=12)
        paths = {'robot_1': row(0, 11, 4), 'robot_2': row(11, 0, 7)}
        bodies = {'robot_1': body(0, 4), 'robot_2': body(11, 7)}
        decisions = table.arbitrate(paths, bodies)
        self.assertTrue(all(d.allowed for d in decisions.values()))

    def test_long_wait_triggers_an_avoid_order(self):
        table = TimeSpaceReservationTable(horizon_steps=12, max_wait_cycles=3)
        # robot_2 waits for robot_1, which holds its grant (e.g. stopped by a
        # person) without the cycle ever closing.
        paths = {'robot_1': [(5, 5)] * 12, 'robot_2': row(2, 8, 5)}
        bodies = {'robot_1': body(5, 5), 'robot_2': body(2, 5)}
        orders = []
        for _ in range(4):
            decisions = table.arbitrate(paths, bodies)
            orders = table.deadlocks(decisions, paths, bodies)
        self.assertEqual([o.robot_id for o in orders], ['robot_2'])

    def test_standoff_lower_priority_gives_way(self):
        paths = {'robot_1': row(2, 8, 5), 'robot_5': row(6, 9, 9)}
        bodies = {'robot_1': body(2, 5), 'robot_5': body(6, 9)}
        positions = {'robot_1': (-5.17, 0.98), 'robot_5': (-6.11, 0.74)}
        orders = standoffs(paths, bodies, positions, {'robot_1': 7.0, 'robot_5': 9.0})
        self.assertEqual([o.robot_id for o in orders], ['robot_5'])
        self.assertIn((2, 5), orders[0].avoid_cells)
        # Not yet stopped long enough, or too far apart: no order.
        self.assertEqual(standoffs(paths, bodies, positions, {'robot_1': 3.0, 'robot_5': 9.0}), [])
        far = {'robot_1': (0.0, 0.0), 'robot_5': (3.0, 0.0)}
        self.assertEqual(standoffs(paths, bodies, far, {'robot_1': 7.0, 'robot_5': 9.0}), [])

    def test_boosted_robot_is_granted_first(self):
        table = TimeSpaceReservationTable(horizon_steps=12)
        paths = {'robot_1': row(2, 8, 5), 'robot_2': row(8, 2, 5)}
        decisions = table.arbitrate(paths, boosted=['robot_2'])
        self.assertTrue(decisions['robot_2'].allowed)
        self.assertFalse(decisions['robot_1'].allowed)


if __name__ == '__main__':
    unittest.main()


class GuardLeavesCrampedSpotTest(unittest.TestCase):
    def test_round22_standoff_is_resolved_by_stepping_aside(self):
        """Measurement run 2, round 22: robot_1 0.5 m from its drop-off,
        robot_4 stopped beside it.  The keep-out sent to robot_4 must contain
        robot_4's own cell (so it steps aside rather than reroutes), and the
        step-aside route must be one the guard lets it drive."""
        from math import hypot
        from warehouse_navigation.dynamic_guard import DynamicGuard, PeerState, peer_agents
        from warehouse_navigation.fleet_planning import PlanningContext
        from warehouse_navigation.grid_map import WarehouseGridMap
        from warehouse_navigation.traffic import standoffs
        grid = WarehouseGridMap()
        r1, r4 = (-5.0, -3.8, -0.21), (-4.19, -4.31, -2.78)

        def body_cells(x, y):
            cx, cy = grid.world_to_cell(x, y)
            return {(cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3)
                    if hypot(grid.cell_to_world((cx + dx, cy + dy))[0] - x,
                             grid.cell_to_world((cx + dx, cy + dy))[1] - y) <= 0.4}
        paths = {'robot_1': [grid.world_to_cell(-4.62, -3.88), grid.world_to_cell(-4.5, -3.8)],
                 'robot_4': [grid.world_to_cell(-4.38, -4.38)] * 4}
        bodies = {'robot_1': body_cells(*r1[:2]), 'robot_4': body_cells(*r4[:2])}
        orders = standoffs(paths, bodies, {'robot_1': r1[:2], 'robot_4': r4[:2]}, {'robot_1': 9.0, 'robot_4': 9.0})
        self.assertEqual([o.robot_id for o in orders], ['robot_4'])
        keep = set(orders[0].avoid_cells)
        self.assertIn(grid.world_to_cell(*r4[:2]), keep)
        context = PlanningContext(grid)
        context.set_avoid(keep, 0.0)
        aside = context.step_aside_cell(0.0, r4, keep, [])
        self.assertIsNotNone(aside)
        route = grid.astar(grid.world_to_cell(*r4[:2]), grid.world_to_cell(*aside), context.blocked(0.0, r4, []) - keep)
        peers = {'robot_1': PeerState(x=r1[0], y=r1[1], yaw=r1[2], speed=0.0, stamp=0.0, path=[(-4.62, -3.88)])}
        decision = DynamicGuard().filter(0.0, r4, 0.3, 0.0, [grid.cell_to_world(c) for c in route[1:]],
                                         peer_agents('robot_4', peers, 0.0))
        self.assertIn(decision.mode, ('go', 'slow', 'turn'))


class GuardBacksAwayFromStandingPersonTest(unittest.TestCase):
    def test_attempt5_round8_robot_is_not_frozen_next_to_person(self):
        """Measurement attempt 5, round 8: robot_1 needed to turn round, a
        person stood 0.6 m away; turning swept its corners into the margin and
        forward motion closed in, so it stayed frozen for 600 s.  Backing away
        opens clearance and must be allowed."""
        from warehouse_navigation.dynamic_guard import Agent, DynamicGuard
        pose = (0.10, -3.92, 0.91)
        person = Agent(-0.02, -3.31, radius=0.25, ident='obstacle_1')
        guard = DynamicGuard()
        guard.obstacles = [person]
        decision = guard.filter(0.0, pose, 0.0, 1.2, [(-0.12, -3.88), (-0.37, -3.88)], [])
        self.assertIn(decision.mode, ('reverse', 'turn', 'go'))
        self.assertTrue(decision.linear < 0.0 or abs(decision.angular) > 0.0)


class GuardTurnsTheOtherWayTest(unittest.TestCase):
    def test_attempt6_round28_robot_turns_away_from_bin(self):
        """Measurement attempt 6, round 28: robot_2 faced west 0.16 m below
        bin_e and had to turn south; the short turn swung a corner into the
        bin, so it stayed frozen for 600 s.  The long way round is clear."""
        import numpy as np
        from warehouse_navigation.dynamic_guard import Agent, DynamicGuard
        xs, ys = np.meshgrid(np.linspace(-3.0, -2.6, 9), [-3.45])
        bin_face = np.column_stack((xs.ravel(), ys.ravel()))
        side = np.column_stack((np.full(5, -2.6), np.linspace(-3.45, -3.05, 5)))
        bin_points = np.vstack((bin_face, side))
        bin_agent = Agent(-2.8, -3.3, radius=0.25, ident='obstacle_4411', points=bin_points)
        guard = DynamicGuard()
        guard.obstacles = [bin_agent]
        pose = (-2.6, -3.84, -3.12)
        # Controller wants to face south (target below): turn with yaw increasing.
        decision = guard.filter(0.0, pose, 0.0, 1.2, [(-2.62, -4.12), (-2.62, -4.37)], [])
        self.assertNotEqual(decision.mode, 'stop')
        self.assertTrue(abs(decision.angular) > 0.0 or decision.linear < 0.0)


class GuardStopsForPersonTurningBackTest(unittest.TestCase):
    def test_crossing_person_walking_into_route_stops_robot(self):
        """Dynamic test 'classical crossing' (2026-12-08 22:44): the person
        turned back south into the robot's path; the robot must be stopped
        (not driving toward the person) when they meet."""
        from warehouse_navigation.dynamic_guard import Agent, DynamicGuard
        pose = (-0.26, -4.16, 0.46)
        person = Agent(0.0, -3.40, vx=0.0, vy=-0.5, radius=0.25, ident='obstacle_1')
        guard = DynamicGuard()
        guard.obstacles = [person]
        path = [(x, -4.12) for x in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)]
        decision = guard.filter(0.0, pose, 0.43, 0.2, path, [])
        self.assertIn(decision.mode, ('stop', 'reverse', 'turn'))
        self.assertLessEqual(decision.linear, 0.0)
