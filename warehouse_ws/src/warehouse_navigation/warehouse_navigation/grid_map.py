"""Static warehouse occupancy grid and an obstacle-safe A* implementation."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import hypot


Cell = tuple[int, int]


@dataclass(frozen=True)
class GridSpec:
    origin_x: float = -6.0
    origin_y: float = -5.5
    resolution: float = 0.25
    width: int = 48
    height: int = 44


class WarehouseGridMap:
    """Occupancy representation matching the three shelf rows in warehouse.world."""

    def __init__(self, spec: GridSpec = GridSpec(), inflation_radius: float = 0.35):
        self.spec = spec
        self.occupied: set[Cell] = set()
        # Shelf x/y extents exactly mirror the SDF shelf collision boxes.
        for shelf_y in (2.7, 0.0, -2.7):
            self._mark_rectangle(-5.25, 5.25, shelf_y - 0.275, shelf_y + 0.275, inflation_radius)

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

    def astar(self, start: Cell, goal: Cell) -> list[Cell]:
        if not self.is_free(start) or not self.is_free(goal):
            return []
        frontier: list[tuple[float, Cell]] = [(0.0, start)]
        came_from: dict[Cell, Cell | None] = {start: None}
        cost_so_far = {start: 0.0}
        while frontier:
            _, current = heappop(frontier)
            if current == goal:
                break
            for neighbor in ((current[0] + 1, current[1]), (current[0] - 1, current[1]),
                             (current[0], current[1] + 1), (current[0], current[1] - 1)):
                if not self.is_free(neighbor):
                    continue
                candidate_cost = cost_so_far[current] + 1.0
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
