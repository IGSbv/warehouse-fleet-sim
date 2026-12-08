"""Fleet traffic arbitration: time-space reservations plus deadlock resolution.

Each cycle the coordinator knows every robot's remaining route (grid cells,
index = step) and the cells its body currently covers.

* ``arbitrate`` grants routes in priority order.  A route is refused when it
  reuses a (cell, step) or swaps an edge with an already granted route, or when
  it runs into the body of a robot that will not move this cycle (parked, or
  itself refused).  Refusals are propagated until stable, so the coordinator
  never grants a route straight through a robot it has just told to wait.
* A robot granted last cycle keeps priority while its grant is actively making
  someone wait (``max_grant_hold`` cycles), so two robots in conflict do not
  swap permission every cycle; waiting age breaks the remaining ties.
* ``deadlocks`` reads the resulting waits-for graph.  A refused robot whose
  wait ends at a parked robot, a cycle of refused robots, or a wait that has
  lasted ``max_wait_cycles`` produces an ``AvoidOrder``: one robot is told to
  route around the others (or step aside when there is no other route).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .grid_map import Cell


@dataclass(frozen=True)
class ReservationDecision:
    allowed: bool
    conflict_with: str = ''
    conflict_cell: tuple = ()
    conflict_step: int = -1
    body_conflict: bool = False   # refused because the route runs into a robot that is not moving


@dataclass(frozen=True)
class AvoidOrder:
    robot_id: str                 # robot that must replan (or step aside)
    avoid_cells: frozenset        # cells to keep out of while it does
    reason: str
    blockers: tuple = ()          # robots it is getting out of the way of


def dilate(cells: Iterable[Cell], radius: int = 1) -> set[Cell]:
    out: set[Cell] = set()
    for x, y in cells:
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                out.add((x + dx, y + dy))
    return out


def robot_number(robot_id: str) -> int:
    digits = ''.join(ch for ch in robot_id.rsplit('_', 1)[-1] if ch.isdigit())
    return int(digits) if digits else 10 ** 6


class TimeSpaceReservationTable:
    def __init__(self, horizon_steps: int = 60, max_grant_hold: int = 15, max_wait_cycles: int = 20):
        self.horizon_steps = horizon_steps
        self.max_grant_hold = max_grant_hold
        self.max_wait_cycles = max_wait_cycles
        self.wait_age: dict[str, int] = {}
        self.grant_streak: dict[str, int] = {}

    # ------------------------------------------------------------ arbitration
    def arbitrate(self, robot_paths: Mapping[str, list[Cell]],
                  bodies: Mapping[str, Iterable[Cell]] | None = None,
                  parked: Iterable[str] = (), boosted: Iterable[str] = ()) -> dict[str, ReservationDecision]:
        """Grant or refuse each robot's route for this cycle.

        ``bodies`` maps every robot (moving, refused or parked) to the cells its
        footprint covers now; ``parked`` robots have no route and never move;
        ``boosted`` robots (currently stepping aside) are considered first.
        """
        bodies = {robot: frozenset(cells) for robot, cells in (bodies or {}).items()}
        parked = set(parked) - set(robot_paths)
        boosted = set(boosted)

        def sticky(robot_id: str) -> int:
            streak = self.grant_streak.get(robot_id, 0)
            return 0 if 0 < streak < self.max_grant_hold else 1

        ordered = sorted(robot_paths, key=lambda robot_id: (
            0 if robot_id in boosted else 1, sticky(robot_id),
            -self.wait_age.get(robot_id, 0), robot_number(robot_id), robot_id))
        refused: dict[str, ReservationDecision] = {}
        # Refusals only grow, so this settles in at most len(ordered) rounds.
        for _ in range(len(ordered) + 1):
            occupancy: dict[tuple[Cell, int], str] = {}
            edges: dict[tuple[Cell, Cell, int], str] = {}
            still = parked | set(refused)
            changed = False
            for robot_id in ordered:
                if robot_id in refused:
                    continue
                decision = self._check(robot_id, robot_paths[robot_id][:self.horizon_steps],
                                       occupancy, edges, bodies, still)
                if decision is not None:
                    refused[robot_id] = decision
                    still.add(robot_id)
                    changed = True
                    continue
                path = robot_paths[robot_id][:self.horizon_steps]
                for step, cell in enumerate(path):
                    occupancy[(cell, step)] = robot_id
                    if step:
                        edges[(path[step - 1], cell, step)] = robot_id
            if not changed:
                break
        decisions = {robot_id: refused.get(robot_id, ReservationDecision(True)) for robot_id in ordered}
        for robot_id, decision in decisions.items():
            if decision.allowed:
                self.wait_age[robot_id] = 0
            else:
                self.wait_age[robot_id] = self.wait_age.get(robot_id, 0) + 1
                self.grant_streak[robot_id] = 0
        blocking = {d.conflict_with for d in decisions.values() if not d.allowed}
        for robot_id, decision in decisions.items():
            if decision.allowed:
                self.grant_streak[robot_id] = (self.grant_streak.get(robot_id, 0) + 1
                                               if robot_id in blocking else 0)
        for robot_id in list(self.wait_age):
            if robot_id not in robot_paths:
                self.wait_age.pop(robot_id, None)
                self.grant_streak.pop(robot_id, None)
        return decisions

    @staticmethod
    def _check(robot_id, path, occupancy, edges, bodies, still) -> ReservationDecision | None:
        own_body = bodies.get(robot_id, frozenset())
        for step, cell in enumerate(path):
            owner = occupancy.get((cell, step))
            if owner and owner != robot_id:
                return ReservationDecision(False, owner, cell, step)
            if step and (cell, path[step - 1], step) in edges:
                return ReservationDecision(False, edges[(cell, path[step - 1], step)], cell, step)
            if step and cell not in own_body:
                for other in still:
                    if other != robot_id and cell in bodies.get(other, ()):
                        return ReservationDecision(False, other, cell, step, body_conflict=True)
        return None

    # ------------------------------------------------------------ deadlocks
    def deadlocks(self, decisions: Mapping[str, ReservationDecision],
                  robot_paths: Mapping[str, list[Cell]], bodies: Mapping[str, Iterable[Cell]],
                  parked: Iterable[str] = ()) -> list[AvoidOrder]:
        """Waits that will never clear on their own, and who should give way."""
        parked = set(parked) - set(robot_paths)
        waits = {robot: d.conflict_with for robot, d in decisions.items() if not d.allowed}
        orders: dict[str, AvoidOrder] = {}

        def keep_out(others: Iterable[str]) -> frozenset:
            cells: set[Cell] = set()
            for other in others:
                # Body + 2 cells and route + 1 cell: a route outside this keeps
                # a robot width plus the guard margin from the other robot.
                cells |= dilate(bodies.get(other, ()), 2)
                cells |= dilate(robot_paths.get(other, [])[:8], 1)
            return frozenset(cells)

        for robot in sorted(waits, key=robot_number):
            chain, current = [robot], waits[robot]
            while current in waits and current not in chain:
                chain.append(current)
                current = waits[current]
            if current in chain:
                cycle = chain[chain.index(current):]
                # The lowest-priority robot in the cycle gives way.
                victim = max(cycle, key=robot_number)
                others = [r for r in cycle if r != victim]
                orders.setdefault(victim, AvoidOrder(victim, keep_out(others), 'deadlock cycle ' + '->'.join(
                    cycle + [cycle[0]]), tuple(others)))
            elif current in parked:
                goal = robot_paths.get(chain[-1], [])[-1:] if robot_paths.get(chain[-1]) else []
                if goal and goal[0] in dilate(bodies.get(current, ()), 1):
                    # The parked robot is sitting on the goal: it must move.
                    orders.setdefault(current, AvoidOrder(
                        current, keep_out([chain[-1]]) | frozenset(dilate(goal, 1)),
                        f'parked on the goal of {chain[-1]}', (chain[-1],)))
                else:
                    orders.setdefault(chain[-1], AvoidOrder(
                        chain[-1], frozenset(dilate(bodies.get(current, ()), 1)),
                        f'route blocked by parked {current}', (current,)))
            elif self.wait_age.get(robot, 0) >= self.max_wait_cycles:
                orders.setdefault(robot, AvoidOrder(robot, keep_out([waits[robot]]),
                                                    f'waited {self.wait_age[robot]} cycles for {waits[robot]}',
                                                    (waits[robot],)))
        return list(orders.values())


def standoffs(robot_paths: Mapping[str, list[Cell]], bodies: Mapping[str, Iterable[Cell]],
              positions: Mapping[str, tuple[float, float]], still_for: Mapping[str, float],
              min_still_s: float = 6.0, max_distance: float = 1.6) -> list[AvoidOrder]:
    """Robots that both have a route but have stood still next to each other.

    The reservation table cannot see this: the robots' routes need not share a
    cell, yet each robot's local guard keeps it stopped for the other (for
    example face to face in an end corridor).  The lower-priority robot gives
    way, exactly as for a reservation deadlock.
    """
    waiting = [r for r in robot_paths if still_for.get(r, 0.0) >= min_still_s and r in positions]
    orders: dict[str, AvoidOrder] = {}
    for i, a in enumerate(sorted(waiting, key=robot_number)):
        for b in sorted(waiting, key=robot_number)[i + 1:]:
            (ax, ay), (bx, by) = positions[a], positions[b]
            if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 > max_distance or b in orders:
                continue
            keep_out = dilate(bodies.get(a, ()), 2) | dilate(robot_paths.get(a, [])[:8], 1)
            orders[b] = AvoidOrder(b, frozenset(keep_out), f'standoff with {a} (both stopped '
                                   f'{min(still_for[a], still_for[b]):.0f} s)', (a,))
    return list(orders.values())
