"""Validation and ordering of room perimeter geometry and openings."""

from dataclasses import dataclass
from math import isfinite
from typing import Dict, List, Optional, Sequence

import glm

from .errors import RoomInputError
from .models import (
    DEFAULT_WALL_HEIGHT,
    DEFAULT_WALL_THICKNESS,
    DOOR,
    Opening,
    Point,
    RoomPlan,
    Wall,
)


_DISTANCE_TOLERANCE = 1e-6
# Openings drawn in CAD rarely sit exactly on the wall line; accept 1 cm.
_OPENING_TOLERANCE = 0.01
_CROSS_TOLERANCE = 1e-9


@dataclass(frozen=True)
class OpeningDraft:
    """An opening as read from the drawing, before it is matched to a wall."""

    kind: str
    start: Point
    end: Point
    sill: float
    height: float


def build_room_plan(
    walls: List[Wall],
    openings: Sequence[OpeningDraft] = (),
    wall_height: float = DEFAULT_WALL_HEIGHT,
    wall_thickness: float = DEFAULT_WALL_THICKNESS,
    warnings: Sequence[str] = (),
) -> RoomPlan:
    """Validate the outline and place the openings on it.

    Problems that leave no usable room (no closed outline, invalid height)
    raise :class:`RoomInputError`. Problems with single elements (an opening
    off the walls, overlapping openings, ...) only drop that element and are
    reported in ``RoomPlan.warnings``, after the ``warnings`` passed in.
    """
    collected = list(warnings)
    if not isfinite(wall_height) or wall_height <= _DISTANCE_TOLERANCE:
        raise RoomInputError("The wall height must be a positive number.")
    if not isfinite(wall_thickness) or wall_thickness < 0:
        raise RoomInputError("The wall thickness must not be negative.")

    usable_walls = [
        wall for wall in walls if not _points_equal(wall.start, wall.end)
    ]
    if len(usable_walls) < len(walls):
        collected.append(
            "{} zero-length wall segment(s) were ignored.".format(
                len(walls) - len(usable_walls)
            )
        )
    if not usable_walls:
        raise RoomInputError("No walls were found in the drawing.")

    ordered_walls = _order_walls(usable_walls)
    _check_simple_outline(ordered_walls)
    outline = RoomPlan(
        tuple(ordered_walls),
        wall_height=wall_height,
        wall_thickness=wall_thickness,
    )
    if not isfinite(outline.area_m2) or outline.area_m2 <= _DISTANCE_TOLERANCE**2:
        raise RoomInputError("The wall outline must enclose a non-zero area.")

    placed = []
    for draft in openings:
        try:
            placed.append(_place_opening(draft, ordered_walls, wall_height))
        except RoomInputError as problem:
            collected.append("{} It was ignored.".format(problem))
    placed = _drop_overlaps(placed, collected)
    placed = _drop_corner_clashes(outline, placed, collected)
    placed.sort(key=lambda opening: (opening.wall_index, opening.start))
    return RoomPlan(
        tuple(ordered_walls),
        tuple(placed),
        wall_height,
        wall_thickness,
        tuple(collected),
    )


def _order_walls(walls: List[Wall]) -> List[Wall]:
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
            raise RoomInputError(
                "The wall segments do not form a closed outline "
                "(open end at ({:.2f}, {:.2f}) m).".format(*current)
            )
        if len(matches) > 1:
            raise RoomInputError(
                "The wall segments branch at ({:.2f}, {:.2f}) m.".format(*current)
            )

        index, next_wall = matches[0]
        used.add(index)
        ordered.append(next_wall)
        current = next_wall.end

    if len(used) != len(walls):
        raise RoomInputError(
            "The wall segments contain disconnected or multiple outlines."
        )
    if not _points_equal(current, start):
        raise RoomInputError("The wall segments do not form a closed outline.")

    ordered[-1] = Wall(ordered[-1].start, start)
    return ordered


def _check_simple_outline(walls: List[Wall]) -> None:
    """Reject outlines that fold back on or cross themselves."""
    count = len(walls)
    for index, wall in enumerate(walls):
        following = walls[(index + 1) % count]
        first, second = glm.dvec2(wall.direction), glm.dvec2(following.direction)
        turn = _cross(first, second)
        alignment = glm.dot(first, second)
        if abs(turn) <= _CROSS_TOLERANCE and alignment < 0:
            raise RoomInputError("The wall outline folds back on itself.")

    for first in range(count):
        for second in range(first + 2, count):
            if first == 0 and second == count - 1:
                continue
            if _segments_touch(walls[first], walls[second]):
                raise RoomInputError("The wall outline crosses itself.")


def _place_opening(
    draft: OpeningDraft, walls: List[Wall], wall_height: float
) -> Opening:
    label = _label(draft.kind)
    where = "from ({:.2f}, {:.2f}) to ({:.2f}, {:.2f}) m".format(
        draft.start[0], draft.start[1], draft.end[0], draft.end[1]
    )
    if not isfinite(draft.height) or draft.height <= _DISTANCE_TOLERANCE:
        raise RoomInputError("{} {} has no height.".format(label, where))
    if not isfinite(draft.sill) or draft.sill < -_OPENING_TOLERANCE:
        raise RoomInputError("{} {} starts below the floor.".format(label, where))
    if draft.sill + draft.height > wall_height + _OPENING_TOLERANCE:
        raise RoomInputError(
            "{} {} is taller than the walls ({:.2f} m).".format(
                label, where, wall_height
            )
        )

    for index, wall in enumerate(walls):
        first = _distance_along(wall, draft.start)
        second = _distance_along(wall, draft.end)
        if first is None or second is None:
            continue
        start, end = sorted((first, second))
        if end - start <= _OPENING_TOLERANCE:
            raise RoomInputError("{} {} has no width.".format(label, where))
        sill = max(0.0, draft.sill)
        return Opening(
            kind=draft.kind,
            wall_index=index,
            start=start,
            end=end,
            sill=sill,
            height=min(draft.height, wall_height - sill),
        )

    raise RoomInputError(
        "{} {} does not lie along a single wall.".format(label, where)
    )


def _drop_overlaps(openings: List[Opening], warnings: List[str]) -> List[Opening]:
    """Keep the first of overlapping openings on a wall, drop the others."""
    kept: List[Opening] = []
    last_end: Dict[int, float] = {}
    for opening in sorted(openings, key=lambda o: (o.wall_index, o.start)):
        previous_end = last_end.get(opening.wall_index)
        if previous_end is not None and opening.start < previous_end - _OPENING_TOLERANCE:
            warnings.append(
                "{} on wall {} ({:.2f} m to {:.2f} m) overlaps another opening. "
                "It was ignored.".format(
                    _label(opening.kind),
                    opening.wall_index + 1,
                    opening.start,
                    opening.end,
                )
            )
            continue
        kept.append(opening)
        last_end[opening.wall_index] = opening.end
    return kept


def _drop_corner_clashes(
    outline: RoomPlan, openings: List[Opening], warnings: List[str]
) -> List[Opening]:
    """At concave corners the exterior face is shorter than the wall."""
    kept = []
    for opening in openings:
        first, last = outline.outer_range(opening.wall_index)
        if (
            opening.start < first - _OPENING_TOLERANCE
            or opening.end > last + _OPENING_TOLERANCE
        ):
            warnings.append(
                "{} on wall {} ({:.2f} m to {:.2f} m) runs into the corner "
                "of a {:.2f} m thick wall. It was ignored.".format(
                    _label(opening.kind),
                    opening.wall_index + 1,
                    opening.start,
                    opening.end,
                    outline.wall_thickness,
                )
            )
            continue
        kept.append(opening)
    return kept


def _label(kind: str) -> str:
    return "Door" if kind == DOOR else "Window"


def _distance_along(wall: Wall, point: Point) -> Optional[float]:
    """Distance of ``point`` along ``wall``, or None if it is not on it."""
    direction = glm.dvec2(wall.direction)
    relative = glm.dvec2(point) - glm.dvec2(wall.start)
    along = glm.dot(relative, direction)
    across = _cross(direction, relative)
    length = wall.length
    if (
        abs(across) > _OPENING_TOLERANCE
        or along < -_OPENING_TOLERANCE
        or along > length + _OPENING_TOLERANCE
    ):
        return None
    return min(max(along, 0.0), length)


def _segments_touch(first: Wall, second: Wall) -> bool:
    p1, p2 = first.start, first.end
    q1, q2 = second.start, second.end
    d1 = _orientation(q1, q2, p1)
    d2 = _orientation(q1, q2, p2)
    d3 = _orientation(p1, p2, q1)
    d4 = _orientation(p1, p2, q2)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True
    return (
        (d1 == 0 and _within_box(q1, q2, p1))
        or (d2 == 0 and _within_box(q1, q2, p2))
        or (d3 == 0 and _within_box(p1, p2, q1))
        or (d4 == 0 and _within_box(p1, p2, q2))
    )


def _cross(first: glm.dvec2, second: glm.dvec2) -> float:
    """z component of the 3D cross product of two plane vectors."""
    return glm.determinant(glm.dmat2(first, second))


def _orientation(origin: Point, target: Point, point: Point) -> int:
    value = _cross(
        glm.dvec2(target) - glm.dvec2(origin), glm.dvec2(point) - glm.dvec2(origin)
    )
    if abs(value) <= _CROSS_TOLERANCE:
        return 0
    return 1 if value > 0 else -1


def _within_box(first: Point, second: Point, point: Point) -> bool:
    low = glm.min(glm.dvec2(first), glm.dvec2(second)) - _DISTANCE_TOLERANCE
    high = glm.max(glm.dvec2(first), glm.dvec2(second)) + _DISTANCE_TOLERANCE
    return all(low[axis] <= point[axis] <= high[axis] for axis in (0, 1))


def _points_equal(first: Point, second: Point) -> bool:
    return glm.distance(glm.dvec2(first), glm.dvec2(second)) <= _DISTANCE_TOLERANCE
