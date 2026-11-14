"""Data models returned by room input readers."""

from dataclasses import dataclass
from typing import Tuple


Point = Tuple[float, float]
Bounds = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Wall:
    start: Point
    end: Point


@dataclass(frozen=True)
class RoomPlan:
    """A closed room perimeter expressed in metres."""

    walls: Tuple[Wall, ...]

    @property
    def vertices(self) -> Tuple[Point, ...]:
        return tuple(wall.start for wall in self.walls)

    @property
    def bounds(self) -> Bounds:
        vertices = self.vertices
        x_values = [point[0] for point in vertices]
        y_values = [point[1] for point in vertices]
        return min(x_values), min(y_values), max(x_values), max(y_values)

    @property
    def area_m2(self) -> float:
        vertices = self.vertices
        return abs(
            sum(
                start[0] * end[1] - end[0] * start[1]
                for start, end in zip(vertices, vertices[1:] + vertices[:1])
            )
        ) / 2.0
