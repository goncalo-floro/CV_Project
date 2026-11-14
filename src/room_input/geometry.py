"""Validation and ordering of room perimeter geometry."""

from math import hypot, isfinite
from typing import List

from .errors import RoomInputError
from .models import Point, RoomPlan, Wall


_DISTANCE_TOLERANCE = 1e-6


def build_room_plan(walls: List[Wall]) -> RoomPlan:
    if not walls:
        raise RoomInputError("No walls were found in the drawing.")

    ordered_walls = _order_walls(walls)
    plan = RoomPlan(tuple(ordered_walls))
    if not isfinite(plan.area_m2) or plan.area_m2 <= _DISTANCE_TOLERANCE**2:
        raise RoomInputError("The wall outline must enclose a non-zero area.")
    return plan


def _order_walls(walls: List[Wall]) -> List[Wall]:
    for wall in walls:
        if _points_equal(wall.start, wall.end):
            raise RoomInputError("A wall LINE cannot have zero length.")

    ordered = [walls[0]]
    used = {0}
    start = walls[0].start
    current = walls[0].end

    while len(used) < len(walls) and not _points_equal(current, start):
        matches = []
        for index, wall in enumerate(walls):
            if index in used:
                continue
            if _points_equal(wall.start, current):
                matches.append((index, Wall(current, wall.end)))
            elif _points_equal(wall.end, current):
                matches.append((index, Wall(current, wall.start)))

        if not matches:
            raise RoomInputError("Wall LINE entities do not form a closed outline.")
        if len(matches) > 1:
            raise RoomInputError("Wall LINE entities branch at a shared endpoint.")

        index, next_wall = matches[0]
        used.add(index)
        ordered.append(next_wall)
        current = next_wall.end

    if len(used) != len(walls):
        raise RoomInputError(
            "Wall LINE entities contain disconnected or multiple outlines."
        )
    if not _points_equal(current, start):
        raise RoomInputError("Wall LINE entities do not form a closed outline.")

    ordered[-1] = Wall(ordered[-1].start, start)
    return ordered


def _points_equal(first: Point, second: Point) -> bool:
    return hypot(first[0] - second[0], first[1] - second[1]) <= _DISTANCE_TOLERANCE
