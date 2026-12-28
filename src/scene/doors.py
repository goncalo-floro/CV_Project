"""The doors between rooms, which the person opens and closes in first person.

Each door is a toggle, like a light: it stays as it was left, so the light
of one room can be seen with the way to the next one open or shut. It only
opens to the side where the plan draws its swing, the area that
``scene.furniture`` keeps free of furniture. The outer doors are not here:
nobody can leave the house, so they stay closed.
"""

from __future__ import annotations

from math import atan2, cos, hypot, pi, sin
from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    from src.room_input.models import InteriorWall, Opening, RoomPlan
    from src.scene.furniture import Player


SWING_SECONDS = 0.6  # from closed to open
FRAME_LINING = 0.03  # how far a frame goes into the opening
FRAME_RELIEF = 0.015  # how far it sticks out of both wall faces
LEAF_CLEARANCE = 0.15  # metres between the middle of the person and a leaf


def has_leaf(door: Opening, wall_height: float) -> bool:
    """Whether ``door`` is a door, and large enough for a frame and a leaf."""
    return (
        door.kind == "door"
        and door.width > 4 * FRAME_LINING
        and min(door.top, wall_height) - door.sill >= 0.5
    )


class InteriorDoor:
    """One door between rooms.

    Attributes:
        openness: 0 is closed, 1 open towards the wall's ``normal``.
        is_open: What it was last told to be; ``openness`` follows.
        has_leaf: False for an opening too small for a leaf: always open.
        width: Of the leaf, which turns around the start of the opening.
        bottom, top: Heights of the leaf.
    """

    def __init__(self, wall: InteriorWall, door: Opening, wall_height: float) -> None:
        self.has_leaf = has_leaf(door, wall_height)
        self.is_open = not self.has_leaf
        self.openness = 1.0 if self.is_open else 0.0
        self.width = door.width - FRAME_LINING
        self.bottom = door.sill
        self.top = min(door.top, wall_height) - FRAME_LINING
        self._hinge = wall.point_at(door.start)
        self._normal = wall.normal
        self._closed_angle = atan2(wall.direction[1], wall.direction[0])
        # An open leaf stands just inside the frame's face, to clear it.
        self._offset = wall.thickness / 2 + FRAME_RELIEF - FRAME_LINING

    def toggle(self) -> None:
        self.is_open = not self.is_open

    def pose(self, openness: float) -> Tuple[float, float, float]:
        """Hinge ``x``, ``y`` and direction (radians) of the leaf. It turns 90
        degrees, slower at the ends, while it slides to the wall's face."""
        part = openness * openness * (3 - 2 * openness)
        (x, y), (nx, ny) = self._hinge, self._normal
        slide = self._offset * part
        return x + nx * slide, y + ny * slide, self._closed_angle + part * pi / 2

    def distance(self, x: float, y: float, openness: float) -> float:
        """From a point on the floor to the leaf, if it were at ``openness``."""
        hinge_x, hinge_y, angle = self.pose(openness)
        dx, dy = x - hinge_x, y - hinge_y
        along = min(self.width, max(0.0, dx * cos(angle) + dy * sin(angle)))
        return hypot(dx - along * cos(angle), dy - along * sin(angle))


class InteriorDoors:
    """Every door between rooms, in the order of ``room.interior_walls`` and
    of each wall's ``doors``. They start closed."""

    def __init__(self, room: RoomPlan) -> None:
        self.doors: List[InteriorDoor] = [
            InteriorDoor(wall, door, room.wall_height)
            for wall in room.interior_walls
            for door in wall.doors
        ]

    @property
    def openness(self) -> List[float]:
        return [door.openness for door in self.doors]

    def update(self, player: Player, seconds: float) -> None:
        """Move the doors for ``seconds``. A leaf that would hit the person
        waits, and goes on once they step aside."""
        step = seconds / SWING_SECONDS
        for door in self.doors:
            now = door.openness
            new = min(1.0, now + step) if door.is_open else max(0.0, now - step)
            if new != now and not _pushes(
                door.distance(player.x, player.y, now), door.distance(player.x, player.y, new)
            ):
                door.openness = new

    def block(self, x: float, y: float, new_x: float, new_y: float) -> bool:
        """Whether a leaf stops the person who walks from one point to the
        other. Walking away from a leaf is always possible, so nobody gets
        stuck (the person can be put anywhere in the editor)."""
        return any(
            door.has_leaf
            and _pushes(door.distance(x, y, door.openness), door.distance(new_x, new_y, door.openness))
            for door in self.doors
        )


def _pushes(before: float, after: float) -> bool:
    """Whether the leaf and the person end too close, and closer than before."""
    return after < LEAF_CLEARANCE and after < before
