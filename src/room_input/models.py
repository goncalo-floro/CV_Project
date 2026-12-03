"""Data models returned by room input readers.

Everything here is plain, immutable data (frozen dataclasses) expressed in
metres. A :class:`RoomPlan` is the single object the rest of the program
receives after a drawing is imported: it holds the walls (the floor
outline), the doors and windows cut into them, the interior walls that
divide the floor into rooms, and a few global values (wall height and
thickness). The derived geometry (area, normals, the
exterior outline, ...) is computed on demand by its properties.

Coordinate system: X/Y lie on the floor plane and Z points up. All the
classes in this module only deal with the 2D floor plane; heights are
plain numbers measured from the floor.
"""

from dataclasses import dataclass
from typing import Tuple

import glm
import numpy as np


# A 2D point / vector on the floor plane: (x, y) in metres.
Point = Tuple[float, float]
# Axis-aligned bounding box: (min_x, min_y, max_x, max_y) in metres.
Bounds = Tuple[float, float, float, float]

# Values of ``Opening.kind``; they are also used as the "role" of a DXF layer.
DOOR = "door"
WINDOW = "window"

# Fallback dimensions (metres) used when the drawing does not provide them.
DEFAULT_WALL_HEIGHT = 2.7  # floor-to-ceiling height
DEFAULT_WALL_THICKNESS = 0.2  # how far the walls grow outwards from the outline
DEFAULT_INTERIOR_WALL_THICKNESS = 0.1  # partitions between rooms
DEFAULT_DOOR_HEIGHT = 2.1  # doors start at the floor and go up to 2.10 m
DEFAULT_WINDOW_SILL = 0.9  # height of the bottom edge of a window
DEFAULT_WINDOW_HEIGHT = 1.2  # window opening height (so the top is at 2.10 m)


@dataclass(frozen=True)
class Wall:
    """One straight wall segment of the floor outline.

    ``start`` and ``end`` are the two ends of the *interior* face of the
    wall, on the floor plane. Inside a :class:`RoomPlan` the walls are
    ordered so that each wall's ``end`` is the next wall's ``start``.
    """

    start: Point
    end: Point

    @property
    def length(self) -> float:
        """Length of the wall in metres (distance between its two ends)."""
        return glm.distance(glm.dvec2(self.start), glm.dvec2(self.end))

    @property
    def direction(self) -> Point:
        """Unit vector pointing from ``start`` to ``end``."""
        return _point(glm.normalize(glm.dvec2(self.end) - glm.dvec2(self.start)))

    def point_at(self, distance: float) -> Point:
        """Point located ``distance`` metres from ``start`` along the wall.

        ``point_at(0)`` is ``start`` and ``point_at(length)`` is ``end``;
        values outside that range extend the wall line beyond its ends.
        """
        return _point(glm.dvec2(self.start) + glm.dvec2(self.direction) * distance)


@dataclass(frozen=True)
class Opening:
    """A door or window cut into one wall.

    ``start`` and ``end`` are distances in metres measured along the wall
    from its start point; ``sill`` and ``height`` are measured from the floor.

    Attributes:
        kind: :data:`DOOR` or :data:`WINDOW`.
        wall_index: Index of the wall (in ``RoomPlan.walls``) that holds it.
        start: Distance from the wall start to the near side of the hole.
        end: Distance from the wall start to the far side (``end > start``).
        sill: Height of the bottom edge of the hole above the floor.
        height: Vertical size of the hole.
    """

    kind: str
    wall_index: int
    start: float
    end: float
    sill: float
    height: float

    @property
    def width(self) -> float:
        """Horizontal size of the hole, in metres."""
        return self.end - self.start

    @property
    def top(self) -> float:
        """Height of the top edge of the hole above the floor."""
        return self.sill + self.height


@dataclass(frozen=True)
class InteriorWall:
    """A straight partition standing inside the floor outline.

    Unlike a :class:`Wall` (the interior face of the outer walls), it is
    described by its *centre line*: the wall is ``thickness`` metres thick,
    half on each side of the line from ``start`` to ``end``, and as tall as
    the room. Its doors and windows go through it; their ``start`` / ``end``
    are distances along the centre line and their ``wall_index`` is the
    index of this wall in ``RoomPlan.interior_walls``.
    """

    start: Point
    end: Point
    thickness: float = DEFAULT_INTERIOR_WALL_THICKNESS
    openings: Tuple["Opening", ...] = ()

    @property
    def length(self) -> float:
        """Length of the centre line, in metres."""
        return glm.distance(glm.dvec2(self.start), glm.dvec2(self.end))

    @property
    def direction(self) -> Point:
        """Unit vector pointing from ``start`` to ``end``."""
        return _point(glm.normalize(glm.dvec2(self.end) - glm.dvec2(self.start)))

    @property
    def normal(self) -> Point:
        """Unit vector perpendicular to the wall (to the left of ``direction``)."""
        dx, dy = self.direction
        return -dy, dx

    def point_at(self, distance: float) -> Point:
        """Point of the centre line ``distance`` metres from ``start``."""
        return _point(glm.dvec2(self.start) + glm.dvec2(self.direction) * distance)

    def side(self, sign: float) -> Wall:
        """One face of the wall as a :class:`Wall`: the left one (``sign`` =
        1, along :attr:`normal`) or the right one (``sign`` = -1)."""
        nx, ny = self.normal
        offset = sign * self.thickness / 2
        return Wall(
            (self.start[0] + nx * offset, self.start[1] + ny * offset),
            (self.end[0] + nx * offset, self.end[1] + ny * offset),
        )

    def footprint(self) -> np.ndarray:
        """The wall seen from above: a (4, 2) rectangle, counter-clockwise."""
        right, left = self.side(-1.0), self.side(1.0)
        return np.array((right.start, right.end, left.end, left.start), dtype=np.float64)

    @property
    def doors(self) -> Tuple["Opening", ...]:
        """Only the openings of this wall that are doors."""
        return tuple(opening for opening in self.openings if opening.kind == DOOR)


@dataclass(frozen=True)
class RoomPlan:
    """A closed room perimeter expressed in metres, with its openings.

    The walls are the interior faces (the floor outline); their thickness
    grows outwards, so areas and dimensions describe the usable space.

    Build it with :func:`room_input.geometry.build_room_plan` (or
    :func:`room_input.load_dxf`), which guarantees that the walls form a
    closed, simple (non self-crossing) polygon and that every opening fits
    in its wall. The walls may run clockwise or counter-clockwise; the
    properties below work out which side is "inside" on their own.
    """

    walls: Tuple[Wall, ...]
    openings: Tuple[Opening, ...] = ()
    wall_height: float = DEFAULT_WALL_HEIGHT
    wall_thickness: float = DEFAULT_WALL_THICKNESS
    # Problems found while importing; the elements involved were skipped.
    warnings: Tuple[str, ...] = ()
    # Partitions inside the outline (each with its own doors and windows).
    interior_walls: Tuple[InteriorWall, ...] = ()

    @property
    def vertices(self) -> Tuple[Point, ...]:
        """Floor outline, in wall order.

        Vertex ``i`` is the start of wall ``i`` (and the end of wall
        ``i - 1``), so the polygon is implicitly closed: the last vertex
        connects back to the first one.
        """
        return tuple(wall.start for wall in self.walls)

    @property
    def vertex_array(self) -> np.ndarray:
        """Floor outline as an (n, 2) array of metres."""
        return np.array(self.vertices, dtype=np.float64)

    @property
    def bounds(self) -> Bounds:
        """Bounding box of the floor outline: ``(min_x, min_y, max_x, max_y)``."""
        vertices = self.vertex_array
        # Column-wise min / max give the smallest and largest x and y.
        (min_x, min_y), (max_x, max_y) = vertices.min(axis=0), vertices.max(axis=0)
        return float(min_x), float(min_y), float(max_x), float(max_y)

    @property
    def signed_area(self) -> float:
        """Shoelace area: positive when the walls run counter-clockwise.

        Shoelace formula: ``A = 1/2 * sum(x_i * y_(i+1) - x_(i+1) * y_i)``.
        ``np.roll(..., -1)`` shifts the arrays so that element ``i`` holds
        vertex ``i + 1`` (wrapping around to vertex 0 at the end).
        The sign of the result tells the winding direction of the outline.
        """
        x, y = self.vertex_array.T
        return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2.0)

    @property
    def area_m2(self) -> float:
        """Floor area in square metres (always positive)."""
        return abs(self.signed_area)

    @property
    def doors(self) -> Tuple[Opening, ...]:
        """Only the openings of the outer walls that are doors."""
        return tuple(opening for opening in self.openings if opening.kind == DOOR)

    @property
    def windows(self) -> Tuple[Opening, ...]:
        """Only the openings of the outer walls that are windows."""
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
        """(n, 2) array with the interior normal of every wall.

        Rotating a direction ``(dx, dy)`` by +90 degrees gives ``(-dy, dx)``,
        which points to the *left* of the wall. For a counter-clockwise
        outline (positive area) the inside of the room is on the left, so
        that is already the interior normal; for a clockwise outline the
        inside is on the right, so the vector is flipped.
        """
        vertices = self.vertex_array
        # Wall i goes from vertex i to vertex i + 1 (wrapping around).
        directions = np.roll(vertices, -1, axis=0) - vertices
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        sign = 1.0 if self.signed_area > 0 else -1.0
        return sign * np.column_stack((-directions[:, 1], directions[:, 0]))

    def offset_outline(self, distance: float) -> np.ndarray:
        """Floor outline moved ``distance`` metres outwards (negative: inwards),
        with mitred corners, as an (n, 2) array.

        Each vertex is shared by two walls: the one *before* it (ending
        there) and the one *after* it (starting there). Moving both walls
        ``distance`` metres along their normals, the new corner is where the
        two moved lines meet. With unit normals ``a`` and ``b`` that point is
        ``vertex + (a + b) * distance / (1 + a . b)``: when the walls are
        straight (``a == b``) this is just ``distance`` along the normal,
        and the sharper the corner, the further the mitre tip moves.
        Here the normals point inwards, hence the minus sign.
        """
        vertices = self.vertex_array
        after = self.interior_normals  # normal of the wall starting at vertex i
        before = np.roll(after, 1, axis=0)  # normal of the wall ending at vertex i
        alignment = np.sum(before * after, axis=1)  # dot product per vertex
        # The clamp keeps very sharp corners finite.
        factor = distance / np.maximum(0.2, 1.0 + alignment)
        return vertices - (before + after) * factor[:, None]

    @property
    def outer_array(self) -> np.ndarray:
        """Exterior outline: the floor outline offset by the wall thickness."""
        return self.offset_outline(self.wall_thickness)

    @property
    def outer_vertices(self) -> Tuple[Point, ...]:
        """Exterior outline as a tuple of ``(x, y)`` points (see :attr:`outer_array`)."""
        return tuple((float(x), float(y)) for x, y in self.outer_array)

    def outer_range(self, wall_index: int) -> Tuple[float, float]:
        """Extent of a wall's exterior face, measured along the interior wall.

        Positions are distances from the interior start point; the exterior
        face is longer than the wall at convex corners and shorter at
        concave ones.
        """
        wall = self.walls[wall_index]
        outer = self.outer_array
        # The two exterior corners of this wall: vertex i and vertex i + 1.
        corners = np.stack((outer[wall_index], outer[(wall_index + 1) % len(outer)]))
        # Projecting them onto the wall direction (dot product) gives their
        # position along the wall, measured from the interior start point.
        first, last = (corners - np.array(wall.start)) @ np.array(wall.direction)
        return float(first), float(last)


def _point(vector: glm.dvec2) -> Point:
    """Convert a PyGLM vector into a plain ``(x, y)`` tuple of floats."""
    return float(vector.x), float(vector.y)
