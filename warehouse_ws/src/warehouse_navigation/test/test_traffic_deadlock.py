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
