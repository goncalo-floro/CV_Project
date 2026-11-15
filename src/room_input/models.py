"""Data models returned by room input readers."""

from dataclasses import dataclass
from math import hypot
from typing import Tuple


Point = Tuple[float, float]
Bounds = Tuple[float, float, float, float]

DOOR = "door"
WINDOW = "window"

DEFAULT_WALL_HEIGHT = 2.7
DEFAULT_DOOR_HEIGHT = 2.1
DEFAULT_WINDOW_SILL = 0.9
DEFAULT_WINDOW_HEIGHT = 1.2


@dataclass(frozen=True)
class Wall:
    start: Point
    end: Point

    @property
    def length(self) -> float:
        return hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    @property
    def direction(self) -> Point:
        """Unit vector pointing from ``start`` to ``end``."""
        length = self.length
        return (
            (self.end[0] - self.start[0]) / length,
            (self.end[1] - self.start[1]) / length,
        )

    def point_at(self, distance: float) -> Point:
        """Point located ``distance`` metres from ``start`` along the wall."""
        dx, dy = self.direction
        return self.start[0] + dx * distance, self.start[1] + dy * distance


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
    """A closed room perimeter expressed in metres, with its openings."""

    walls: Tuple[Wall, ...]
    openings: Tuple[Opening, ...] = ()
    wall_height: float = DEFAULT_WALL_HEIGHT

    @property
    def vertices(self) -> Tuple[Point, ...]:
        """Floor outline, in wall order."""
        return tuple(wall.start for wall in self.walls)

    @property
    def bounds(self) -> Bounds:
        vertices = self.vertices
        x_values = [point[0] for point in vertices]
        y_values = [point[1] for point in vertices]
        return min(x_values), min(y_values), max(x_values), max(y_values)

    @property
    def signed_area(self) -> float:
        """Shoelace area: positive when the walls run counter-clockwise."""
        vertices = self.vertices
        return sum(
            start[0] * end[1] - end[0] * start[1]
            for start, end in zip(vertices, vertices[1:] + vertices[:1])
        ) / 2.0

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
        dx, dy = self.walls[wall_index].direction
        if self.signed_area > 0:
            return -dy, dx
        return dy, -dx
