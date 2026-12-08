import unittest

from warehouse_navigation.grid_map import WarehouseGridMap
from warehouse_navigation.traffic import TimeSpaceReservationTable


class NavigationPrimitivesTest(unittest.TestCase):
    def test_astar_routes_without_crossing_shelf(self):
        grid = WarehouseGridMap()
        path = grid.astar(grid.world_to_cell(-5.0, -4.5), grid.world_to_cell(4.0, -4.5))
        self.assertGreater(len(path), 2)
        self.assertTrue(all(grid.is_free(cell) for cell in path))

    def test_astar_refuses_shelf_goal(self):
        grid = WarehouseGridMap()
        self.assertEqual(grid.astar(grid.world_to_cell(-5.0, -4.5), grid.world_to_cell(0.0, 0.0)), [])

    def test_time_space_reservations_reject_head_on_swap(self):
        table = TimeSpaceReservationTable()
        result = table.arbitrate({
            'robot_1': [(1, 1), (2, 1)],
            'robot_2': [(2, 1), (1, 1)],
        })
        self.assertTrue(result['robot_1'].allowed)
        self.assertFalse(result['robot_2'].allowed)

    def test_grant_is_sticky_then_hands_over(self):
        table = TimeSpaceReservationTable(max_grant_hold=4)
        paths = {'robot_1': [(1, 1), (2, 1)], 'robot_2': [(2, 1), (1, 1)]}
        winners = [next(r for r, d in table.arbitrate(paths).items() if d.allowed) for _ in range(6)]
        # The first grant persists instead of alternating every cycle, then
        # the waiting robot gets its turn once the hold limit is reached.
        self.assertEqual(winners[:4], ['robot_1'] * 4)
        self.assertEqual(winners[4], 'robot_2')


if __name__ == '__main__':
    unittest.main()
