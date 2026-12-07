"""Time-space grid reservations with aging priority to avoid permanent yielding."""

from dataclasses import dataclass
from typing import Mapping

from .grid_map import Cell


@dataclass(frozen=True)
class ReservationDecision:
    allowed: bool
    conflict_with: str = ''
    conflict_cell: tuple = ()
    conflict_step: int = -1


class TimeSpaceReservationTable:
    def __init__(self, horizon_steps: int = 60):
        self.horizon_steps = horizon_steps
        self.wait_age: dict[str, int] = {}

    def arbitrate(self, robot_paths: Mapping[str, list[Cell]]) -> dict[str, ReservationDecision]:
        """Reserve (cell, time) slots; prevent same-cell and head-on edge conflicts.

        Waiting age breaks repeated ties, so denied robots eventually receive the
        first reservation window rather than remaining in a permanent deadlock.
        """
        occupancy: dict[tuple[Cell, int], str] = {}
        edges: dict[tuple[Cell, Cell, int], str] = {}
        decisions: dict[str, ReservationDecision] = {}
        ordered = sorted(robot_paths, key=lambda robot_id: (-self.wait_age.get(robot_id, 0), robot_id))
        for robot_id in ordered:
            path = robot_paths[robot_id][:self.horizon_steps]
            conflict = ''
            conflict_cell, conflict_step = (), -1
            for step, cell in enumerate(path):
                owner = occupancy.get((cell, step))
                if owner and owner != robot_id:
                    conflict, conflict_cell, conflict_step = owner, cell, step
                    break
                if step and (cell, path[step - 1], step) in edges:
                    conflict = edges[(cell, path[step - 1], step)]
                    conflict_cell, conflict_step = cell, step
                    break
            if conflict:
                decisions[robot_id] = ReservationDecision(False, conflict, conflict_cell, conflict_step)
                self.wait_age[robot_id] = self.wait_age.get(robot_id, 0) + 1
                continue
            for step, cell in enumerate(path):
                occupancy[(cell, step)] = robot_id
                if step:
                    edges[(path[step - 1], cell, step)] = robot_id
            decisions[robot_id] = ReservationDecision(True)
            self.wait_age[robot_id] = 0
        return decisions
