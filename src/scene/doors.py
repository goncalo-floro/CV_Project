"""The doors between rooms, which open for the person in first person.

A door opens when the person comes close looking at it (or is about to
touch it), away from them, and closes once they are gone. The outer doors are not here:
nobody can leave the house, so they stay closed.
"""

from __future__ import annotations

from math import cos, hypot, sin
from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    from src.room_input.models import RoomPlan
    from src.scene.furniture import Player


OPEN_DISTANCE = 1.6  # metres to the middle of the door, looking at it
TOUCH_DISTANCE = 0.9  # opens at this distance whatever the person looks at
CLOSE_DISTANCE = 2.1
SWING_SECONDS = 0.45  # from closed to open
_LOOKING_AT = 0.5  # cosine of the angle between the view and the door


class InteriorDoors:
    """How open each door between rooms is.

    ``openness`` has one value per door, in the order of
    ``room.interior_walls`` and of each wall's ``doors``: 0 is closed, 1 open
    towards the wall's ``normal`` and -1 open towards the other side.
    """

    def __init__(self, room: RoomPlan) -> None:
        self._centres: List[Tuple[float, float]] = [
            wall.point_at((door.start + door.end) / 2)
            for wall in room.interior_walls
            for door in wall.doors
        ]
        self._normals = [wall.normal for wall in room.interior_walls for _ in wall.doors]
        self._opening = [False] * len(self._centres)
        self.openness = [0.0] * len(self._centres)

    def reset(self, player: Player) -> None:
        """Close every door, except the ones the person is standing at."""
        self._opening = [False] * len(self._centres)
        self.openness = [0.0] * len(self._centres)
        self.update(player, 0.0)
        self.openness = [
            self._away_from(player, index) if opening else 0.0
            for index, opening in enumerate(self._opening)
        ]

    def _away_from(self, player: Player, index: int) -> float:
        """The side a door opens to, 1 or -1: the one the person is not on."""
        (x, y), (nx, ny) = self._centres[index], self._normals[index]
        return -1.0 if (player.x - x) * nx + (player.y - y) * ny > 0 else 1.0

    def update(self, player: Player, seconds: float) -> None:
        """Move the doors for ``seconds``, with the person where they are now."""
        step = seconds / SWING_SECONDS
        for index, (x, y) in enumerate(self._centres):
            dx, dy = x - player.x, y - player.y
            distance = hypot(dx, dy)
            looking = dx * cos(player.yaw) + dy * sin(player.yaw) >= _LOOKING_AT * distance
            if distance < TOUCH_DISTANCE or (distance < OPEN_DISTANCE and looking):
                self._opening[index] = True
            elif distance > CLOSE_DISTANCE:
                self._opening[index] = False
            # Once it starts to open, a door keeps its side until it is closed.
            now = self.openness[index]
            side = self._away_from(player, index) if now == 0 else (1.0 if now > 0 else -1.0)
            change = step if self._opening[index] else -step
            self.openness[index] = side * min(1.0, max(0.0, abs(now) + change))
