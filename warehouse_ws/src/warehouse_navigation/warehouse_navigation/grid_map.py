"""Static warehouse occupancy grid and an obstacle-safe A* implementation."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import hypot
from typing import Iterable


Cell = tuple[int, int]
Rectangle = tuple[float, float, float, float]  # xmin, xmax, ymin, ymax

# Collision boxes in warehouse.world that a 2-D LiDAR at 0.23 m can see: the
# three shelf rows and the four perimeter walls.  Everything else on the floor
# (bays, lane paint, docks) is visual only.
SHELF_ROW_Y = (2.7, 0.0, -2.7)
SHELF_RECTANGLES: tuple[Rectangle, ...] = tuple(
    (-5.25, 5.25, shelf_y - 0.275, shelf_y + 0.275) for shelf_y in SHELF_ROW_Y)
WALL_RECTANGLES: tuple[Rectangle, ...] = (
    (-7.08, -6.92, -6.08, 6.08), (6.92, 7.08, -6.08, 6.08),
    (-7.08, 7.08, -6.08, -5.92), (-7.08, 7.08, 5.92, 6.08),
)
STATIC_RECTANGLES: tuple[Rectangle, ...] = SHELF_RECTANGLES + WALL_RECTANGLES


def distance_to_rectangle(x: float, y: float, rectangle: Rectangle) -> float:
    """Euclidean distance from a point to an axis-aligned box (0 inside)."""
    xmin, xmax, ymin, ymax = rectangle
    return hypot(max(xmin - x, 0.0, x - xmax), max(ymin - y, 0.0, y - ymax))


def static_clearance(x: float, y: float) -> float:
    return min(distance_to_rectangle(x, y, rectangle) for rectangle in STATIC_RECTANGLES)


# Traffic rules (soft costs, so short single-robot trips stay direct):
# * the end corridors beyond the rack rows are one-way, forming a loop:
#   up the west end (+y), down the east end (-y);
# * inside the rack-length aisles robots keep right: eastbound traffic uses
#   the south half of the aisle and westbound traffic the north half.
RACK_END_X = 5.25
AISLES = ((-5.92, -2.975), (-2.425, -0.275), (0.275, 2.425), (2.975, 5.92))


def traffic_penalty(x: float, y: float, dx: int, dy: int,
                    keep_right_weight: float = 0.6, one_way_weight: float = 3.0) -> float:
    """Extra cost for moving from a cell centred at (x, y) by (dx, dy) cells."""
    if dy and abs(x) > RACK_END_X and -3.2 < y < 3.2:
        wanted = 1 if x < 0.0 else -1
        return one_way_weight if dy != wanted else 0.0
    if dx and abs(x) <= RACK_END_X:
        for low, high in AISLES:
            if low <= y <= high:
                centre, half = 0.5 * (low + high), 0.5 * (high - low)
                # +1 at the left-hand wall of the direction of travel, -1 at the right.
                offset = (y - centre) / half if dx > 0 else (centre - y) / half
                return keep_right_weight * min(max(offset + 1.0, 0.0), 2.0) / 2.0
    return 0.0


@dataclass(frozen=True)
class GridSpec:
    # Covers the whole floor inside the end walls (x = +/-6.92) so the end
    # corridors beyond the rack rows have room for more than one lane.
    origin_x: float = -6.5
    origin_y: float = -5.5
    resolution: float = 0.25
    width: int = 52
    height: int = 44


class WarehouseGridMap:
    """Occupancy representation matching the three shelf rows in warehouse.world."""

    def __init__(self, spec: GridSpec = GridSpec(), inflation_radius: float = 0.35,
                 preferred_clearance: float = 0.50, clearance_penalty: float = 4.0,
                 traffic_rules: bool = True):
        self.spec = spec
        self.occupied: set[Cell] = set()
        # Shelf x/y extents exactly mirror the SDF shelf collision boxes.
        for xmin, xmax, ymin, ymax in SHELF_RECTANGLES:
            self._mark_rectangle(xmin, xmax, ymin, ymax, inflation_radius)
        # Cells closer than ``preferred_clearance`` to a shelf or wall stay
        # legal (goals beside a rack must remain reachable) but cost extra, so
        # through-routes keep the robot body and the 0.39 m LiDAR safety
        # envelope away from rack faces and rack ends.
        self.preferred_clearance = preferred_clearance
        self.clearance_penalty = clearance_penalty
        self.traffic_rules = traffic_rules
        self.step_cost: dict[Cell, float] = {}
        for x_index in range(self.spec.width):
            for y_index in range(self.spec.height):
                cell = (x_index, y_index)
                clearance = static_clearance(*self.cell_to_world(cell))
                shortfall = max(0.0, preferred_clearance - clearance) / max(preferred_clearance, 1e-6)
                self.step_cost[cell] = 1.0 + clearance_penalty * min(1.0, shortfall * 4.0)

    def _mark_rectangle(self, xmin: float, xmax: float, ymin: float, ymax: float, inflation: float) -> None:
        for x_index in range(self.spec.width):
            for y_index in range(self.spec.height):
                x, y = self.cell_to_world((x_index, y_index))
                if xmin - inflation <= x <= xmax + inflation and ymin - inflation <= y <= ymax + inflation:
                    self.occupied.add((x_index, y_index))

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.spec.width and 0 <= cell[1] < self.spec.height

    def is_free(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and cell not in self.occupied

    def world_to_cell(self, x: float, y: float) -> Cell:
        return (
            int((x - self.spec.origin_x) / self.spec.resolution),
            int((y - self.spec.origin_y) / self.spec.resolution),
        )

    def cell_to_world(self, cell: Cell) -> tuple[float, float]:
        return (
            self.spec.origin_x + (cell[0] + 0.5) * self.spec.resolution,
            self.spec.origin_y + (cell[1] + 0.5) * self.spec.resolution,
        )

    def occupancy_data(self) -> list[int]:
        return [100 if (x, y) in self.occupied else 0
                for y in range(self.spec.height) for x in range(self.spec.width)]

    def astar(self, start: Cell, goal: Cell, blocked: Iterable[Cell] = (),
              extra_cost: dict[Cell, float] | None = None) -> list[Cell]:
        """Clearance-weighted 4-connected A*.

        ``blocked`` adds temporary obstacles (for example a stalled robot) for
        this query only; the start and goal cells are never blocked by it.
        ``extra_cost`` adds a per-cell cost (e.g. near a pallet seen by LiDAR).
        """
        extra_cost = extra_cost or {}
        if not self.is_free(start) or not self.is_free(goal):
            return []
        temporary = set(blocked) - {start, goal}
        frontier: list[tuple[float, Cell]] = [(0.0, start)]
        came_from: dict[Cell, Cell | None] = {start: None}
        cost_so_far = {start: 0.0}
        while frontier:
            _, current = heappop(frontier)
            if current == goal:
                break
            for neighbor in ((current[0] + 1, current[1]), (current[0] - 1, current[1]),
                             (current[0], current[1] + 1), (current[0], current[1] - 1)):
                if not self.is_free(neighbor) or neighbor in temporary:
                    continue
                candidate_cost = cost_so_far[current] + self.step_cost[neighbor] + extra_cost.get(neighbor, 0.0)
                if self.traffic_rules:
                    candidate_cost += traffic_penalty(*self.cell_to_world(current),
                                                      neighbor[0] - current[0], neighbor[1] - current[1])
                if candidate_cost < cost_so_far.get(neighbor, float('inf')):
                    cost_so_far[neighbor] = candidate_cost
                    heuristic = hypot(goal[0] - neighbor[0], goal[1] - neighbor[1])
                    heappush(frontier, (candidate_cost + heuristic, neighbor))
                    came_from[neighbor] = current
        if goal not in came_from:
            return []
        path: list[Cell] = []
        current: Cell | None = goal
        while current is not None:
            path.append(current)
            current = came_from[current]
        return list(reversed(path))
