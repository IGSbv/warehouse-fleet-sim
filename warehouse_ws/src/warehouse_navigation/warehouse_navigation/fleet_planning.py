"""Planning context shared by the classical and RL controllers.

The static map only knows racks and walls.  Real floors also have pallets,
carts, people standing still and other vendors' vehicles.  This module keeps

* an ``ObstacleLayer``: grid cells covered by LiDAR clusters that have stood
  still for a while (from the dynamic guard's tracker).  Cells are forgotten
  when the LiDAR sees through them, or some time after they were last seen;
* the cells of parked fleet peers (stationary, no route);
* temporary keep-out cells ordered by the traffic coordinator (``AvoidOrder``);

and turns them into ``blocked`` cells plus a soft ``extra_cost`` around
obstacles for ``WarehouseGridMap.astar``.  It also picks a step-aside cell
when a robot has to get out of the way and has nowhere else to go.
"""

from __future__ import annotations

from collections import deque
from math import atan2, cos, hypot, sin

import numpy as np

from .grid_map import Cell, WarehouseGridMap

LIDAR_OFFSET_X = 0.12


class ObstacleLayer:
    def __init__(self, grid: WarehouseGridMap, min_still_s: float = 1.5,
                 forget_in_view_s: float = 3.0, forget_out_of_view_s: float = 20.0):
        self.grid = grid
        self.min_still_s = min_still_s
        self.forget_in_view_s = forget_in_view_s
        self.forget_out_of_view_s = forget_out_of_view_s
        self.cells: dict[Cell, float] = {}   # cell -> last time it was seen occupied
        self.version = 0

    def update(self, stamp: float, pose, ranges: np.ndarray, angles: np.ndarray,
               stationary_points: list[np.ndarray]) -> None:
        before = set(self.cells)
        for points in stationary_points:
            for px, py in points:
                cell = self.grid.world_to_cell(float(px), float(py))
                if self.grid.in_bounds(cell):
                    self.cells[cell] = stamp
        if self.cells and ranges is not None:
            x, y, yaw = pose
            lx, ly = x + LIDAR_OFFSET_X * cos(yaw), y + LIDAR_OFFSET_X * sin(yaw)
            increment = float(angles[1] - angles[0]) if len(angles) > 1 else 1.0
            for cell, last in list(self.cells.items()):
                if last == stamp:
                    continue
                cx, cy = self.grid.cell_to_world(cell)
                distance = hypot(cx - lx, cy - ly)
                bearing = atan2(sin(atan2(cy - ly, cx - lx) - yaw), cos(atan2(cy - ly, cx - lx) - yaw))
                index = int(round((bearing - float(angles[0])) / increment)) % len(ranges)
                window = ranges[[(index + k) % len(ranges) for k in (-1, 0, 1)]]
                in_view = distance < 5.5
                seen_through = in_view and np.all(np.isfinite(window)) and np.min(window) > distance + 0.30
                seen_through = seen_through or (in_view and np.all(~np.isfinite(window)))
                age = stamp - last
                if seen_through or (in_view and age > self.forget_in_view_s) or age > self.forget_out_of_view_s:
                    del self.cells[cell]
        if set(self.cells) != before:
            self.version += 1

    def occupied(self) -> set[Cell]:
        return set(self.cells)


def cells_within(grid: WarehouseGridMap, centres: list[tuple[float, float]], radius: float) -> set[Cell]:
    out: set[Cell] = set()
    reach = int(radius / grid.spec.resolution) + 1
    for x, y in centres:
        cx, cy = grid.world_to_cell(x, y)
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                cell = (cx + dx, cy + dy)
                wx, wy = grid.cell_to_world(cell)
                if grid.in_bounds(cell) and hypot(wx - x, wy - y) <= radius:
                    out.add(cell)
    return out


def inflate_cells(grid: WarehouseGridMap, cells: set[Cell], radius: float) -> set[Cell]:
    return cells_within(grid, [grid.cell_to_world(c) for c in cells], radius)


class PlanningContext:
    """Dynamic additions to the static map for one robot's A* queries."""

    def __init__(self, grid: WarehouseGridMap, obstacle_inflation: float = 0.40,
                 soft_radius: float = 0.75, soft_cost: float = 2.0, parked_radius: float = 0.50):
        self.grid = grid
        self.layer = ObstacleLayer(grid)
        self.obstacle_inflation = obstacle_inflation
        self.soft_radius = soft_radius
        self.soft_cost = soft_cost
        self.parked_radius = parked_radius
        self.avoid_cells: set[Cell] = set()
        self.avoid_until = 0.0

    def set_avoid(self, cells: set[Cell], now: float, hold_s: float = 15.0) -> None:
        self.avoid_cells = set(cells)
        self.avoid_until = now + hold_s

    def blocked(self, now: float, pose, parked_peers: list[tuple[float, float]]) -> set[Cell]:
        """Cells A* must not use right now (never the robot's own surroundings)."""
        blocked = inflate_cells(self.grid, self.layer.occupied(), self.obstacle_inflation)
        blocked |= cells_within(self.grid, parked_peers, self.parked_radius)
        if now < self.avoid_until:
            blocked |= self.avoid_cells
        if pose is not None:
            blocked -= cells_within(self.grid, [(pose[0], pose[1])], 0.45)
        return blocked

    def extra_cost(self) -> dict[Cell, float]:
        soft = inflate_cells(self.grid, self.layer.occupied(), self.soft_radius)
        return {cell: self.soft_cost for cell in soft}

    def plan(self, now: float, pose, goal_xy, parked_peers, extra_blocked=()) -> list[Cell]:
        start = self.grid.world_to_cell(pose[0], pose[1])
        goal = self.grid.world_to_cell(goal_xy[0], goal_xy[1])
        blocked = self.blocked(now, pose, parked_peers) | set(extra_blocked)
        return self.grid.astar(start, goal, blocked, self.extra_cost())

    def route_blocked(self, now: float, pose, waypoints: list[tuple[float, float]], parked_peers,
                      lookahead: int = 24) -> bool:
        """Does the next part of the route run into a newly known obstacle?"""
        if not waypoints:
            return False
        blocked = self.blocked(now, pose, parked_peers)
        goal_cell = self.grid.world_to_cell(*waypoints[-1])
        return any(self.grid.world_to_cell(x, y) in blocked and self.grid.world_to_cell(x, y) != goal_cell
                   for x, y in waypoints[:lookahead])

    def step_aside_cell(self, now: float, pose, keep_out: set[Cell], parked_peers,
                        max_distance: float = 3.0, crowd: set[Cell] = frozenset()) -> tuple[float, float] | None:
        """Nearby reachable free cell well away from ``keep_out`` (breadth-first).

        ``crowd`` are cells near every other robot (not only those the order
        names): the chosen spot should not park this robot next to a third one.
        """
        grid = self.grid
        start = grid.world_to_cell(pose[0], pose[1])
        blocked = (self.blocked(now, pose, parked_peers) - keep_out) | set()
        danger = inflate_cells(grid, keep_out, 0.5) | keep_out | set(crowd)
        queue = deque([(start, 0.0)])
        seen = {start}
        best, best_score = None, -1e9
        fallback, fallback_score = None, -1e9   # best cell even if still near the keep-out area
        keep_out_world = [grid.cell_to_world(c) for c in set(keep_out) | set(crowd)] or [(pose[0], pose[1])]
        while queue:
            cell, travelled = queue.popleft()
            if travelled > max_distance:
                continue
            if cell != start and cell not in keep_out:
                wx, wy = grid.cell_to_world(cell)
                separation = min(hypot(wx - kx, wy - ky) for kx, ky in keep_out_world)
                score = min(separation, 1.5) * 3.0 - travelled - 0.5 * (grid.step_cost.get(cell, 1.0) - 1.0)
                if cell not in danger and score > best_score:
                    best, best_score = cell, score
                if travelled >= 0.5 and score > fallback_score:
                    fallback, fallback_score = cell, score
            for neighbour in ((cell[0] + 1, cell[1]), (cell[0] - 1, cell[1]),
                              (cell[0], cell[1] + 1), (cell[0], cell[1] - 1)):
                if neighbour in seen or not grid.is_free(neighbour) or neighbour in blocked:
                    continue
                # Moving through the keep-out area is allowed only to leave it.
                if neighbour in keep_out and cell not in keep_out:
                    continue
                # Do not squeeze past another robot to reach the spot (it may
                # be the very robot we are giving way to); only leaving our own
                # surroundings may cross a neighbour's zone.
                if neighbour in crowd:
                    nx, ny = grid.cell_to_world(neighbour)
                    if hypot(nx - pose[0], ny - pose[1]) > 0.6:
                        continue
                seen.add(neighbour)
                queue.append((neighbour, travelled + grid.spec.resolution))
        best = best if best is not None else fallback
        return grid.cell_to_world(best) if best is not None else None


def parked_peer_positions(peers, now: float, timeout_s: float = 1.0) -> list[tuple[float, float]]:
    """Fleet peers standing still with no route: obstacles for planning."""
    return [(p.x, p.y) for p in peers.values()
            if now - p.stamp <= timeout_s and abs(p.speed) < 0.05 and not p.path]


def crowd_cells(grid: WarehouseGridMap, peers, now: float, timeout_s: float = 1.0) -> set[Cell]:
    """Cells within 0.75 m of any fresh fleet peer and of its next few route points."""
    centres = []
    for p in peers.values():
        if now - p.stamp > timeout_s:
            continue
        centres.append((p.x, p.y))
        centres.extend(tuple(q) for q in p.path[1:6])
    return cells_within(grid, centres, 0.75)


# Parking spots along the south wall for the first five robots, 1.4 m apart:
# with 1 m spacing a robot could not drive in between two parked neighbours
# while keeping the guard's 0.18 m margin, and was left standing in the lane
# (measurement attempt 4).  x = -0.8 keeps 0.26 m from the person crossing at
# x = 0; the south AGV lane starts at x = 1.
SOUTH_PARKING_X = (-6.4, -5.0, -3.6, -2.2, -0.8)


def parking_spot(robot_id: str, spawn_xy: tuple[float, float], parking_y: float) -> tuple[float, float]:
    digits = ''.join(ch for ch in robot_id.rsplit('_', 1)[-1] if ch.isdigit())
    number = int(digits) if digits else 0
    if spawn_xy[1] < 0.0 and 1 <= number <= len(SOUTH_PARKING_X):
        return (SOUTH_PARKING_X[number - 1], -parking_y)
    return (spawn_xy[0], -parking_y if spawn_xy[1] < 0.0 else parking_y)
