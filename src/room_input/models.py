"""Data models returned by room input readers."""

from dataclasses import dataclass
from typing import Tuple

import glm
import numpy as np


Point = Tuple[float, float]
Bounds = Tuple[float, float, float, float]

DOOR = "door"
WINDOW = "window"

DEFAULT_WALL_HEIGHT = 2.7
DEFAULT_WALL_THICKNESS = 0.2
DEFAULT_DOOR_HEIGHT = 2.1
DEFAULT_WINDOW_SILL = 0.9
DEFAULT_WINDOW_HEIGHT = 1.2


@dataclass(frozen=True)
class Wall:
    start: Point
    end: Point

    @property
    def length(self) -> float:
        return glm.distance(glm.dvec2(self.start), glm.dvec2(self.end))

    @property
    def direction(self) -> Point:
        """Unit vector pointing from ``start`` to ``end``."""
        return _point(glm.normalize(glm.dvec2(self.end) - glm.dvec2(self.start)))

    def point_at(self, distance: float) -> Point:
        """Point located ``distance`` metres from ``start`` along the wall."""
        return _point(glm.dvec2(self.start) + glm.dvec2(self.direction) * distance)


@dataclass(frozen=True)
class Opening:
    """A door or window cut into one wall.

    ``start`` and ``end`` are distances in metres measured along the wall
    from its start point; ``sill`` and ``height`` are measured from the floor.
    """

    kind: str
    wall_index: int
    start: float
    end: float
    sill: float
    height: float

    @property
    def width(self) -> float:
        return self.end - self.start

    @property
    def top(self) -> float:
        return self.sill + self.height


@dataclass(frozen=True)
class RoomPlan:
    """A closed room perimeter expressed in metres, with its openings.

    The walls are the interior faces (the floor outline); their thickness
    grows outwards, so areas and dimensions describe the usable space.
    """

    walls: Tuple[Wall, ...]
    openings: Tuple[Opening, ...] = ()
    wall_height: float = DEFAULT_WALL_HEIGHT
    wall_thickness: float = DEFAULT_WALL_THICKNESS
    # Problems found while importing; the elements involved were skipped.
    warnings: Tuple[str, ...] = ()

    @property
    def vertices(self) -> Tuple[Point, ...]:
        """Floor outline, in wall order."""
        return tuple(wall.start for wall in self.walls)

    @property
    def vertex_array(self) -> np.ndarray:
        """Floor outline as an (n, 2) array of metres."""
        return np.array(self.vertices, dtype=np.float64)

    @property
    def bounds(self) -> Bounds:
        vertices = self.vertex_array
        (min_x, min_y), (max_x, max_y) = vertices.min(axis=0), vertices.max(axis=0)
        return float(min_x), float(min_y), float(max_x), float(max_y)

    @property
    def signed_area(self) -> float:
        """Shoelace area: positive when the walls run counter-clockwise."""
        x, y = self.vertex_array.T
        return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2.0)

    @property
    def area_m2(self) -> float:
        return abs(self.signed_area)

    @property
    def doors(self) -> Tuple[Opening, ...]:
        return tuple(opening for opening in self.openings if opening.kind == DOOR)

    @property
    def windows(self) -> Tuple[Opening, ...]:
        return tuple(
            opening for opening in self.openings if opening.kind == WINDOW
        )

    def openings_on(self, wall_index: int) -> Tuple[Opening, ...]:
        """Openings of one wall, sorted along the wall."""
        return tuple(
            sorted(
                (
                    opening
                    for opening in self.openings
                    if opening.wall_index == wall_index
                ),
                key=lambda opening: opening.start,
            )
        )

    def interior_normal(self, wall_index: int) -> Point:
        """Unit vector perpendicular to a wall, pointing into the room."""
        x, y = self.interior_normals[wall_index]
        return float(x), float(y)

    @property
    def interior_normals(self) -> np.ndarray:
        """(n, 2) array with the interior normal of every wall."""
        vertices = self.vertex_array
        directions = np.roll(vertices, -1, axis=0) - vertices
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        sign = 1.0 if self.signed_area > 0 else -1.0
        return sign * np.column_stack((-directions[:, 1], directions[:, 0]))

    def offset_outline(self, distance: float) -> np.ndarray:
        """Floor outline moved ``distance`` metres outwards (negative: inwards),
        with mitred corners, as an (n, 2) array."""
        vertices = self.vertex_array
        after = self.interior_normals
        before = np.roll(after, 1, axis=0)
        alignment = np.sum(before * after, axis=1)
        # The clamp keeps very sharp corners finite.
        factor = distance / np.maximum(0.2, 1.0 + alignment)
        return vertices - (before + after) * factor[:, None]

    @property
    def outer_array(self) -> np.ndarray:
        """Exterior outline: the floor outline offset by the wall thickness."""
        return self.offset_outline(self.wall_thickness)

    @property
    def outer_vertices(self) -> Tuple[Point, ...]:
        return tuple((float(x), float(y)) for x, y in self.outer_array)

    def outer_range(self, wall_index: int) -> Tuple[float, float]:
        """Extent of a wall's exterior face, measured along the interior wall.

        Positions are distances from the interior start point; the exterior
        face is longer than the wall at convex corners and shorter at
        concave ones.
        """
        wall = self.walls[wall_index]
        outer = self.outer_array
        corners = np.stack((outer[wall_index], outer[(wall_index + 1) % len(outer)]))
        first, last = (corners - np.array(wall.start)) @ np.array(wall.direction)
        return float(first), float(last)


def _point(vector: glm.dvec2) -> Point:
    return float(vector.x), float(vector.y)
