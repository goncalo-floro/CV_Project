"""First-person camera: walking around the room at eye height.

The camera stands at a floor position ``(x, y)`` with the eyes
:data:`EYE_HEIGHT` metres above the floor, and looks in the direction given
by ``yaw`` (around the vertical axis) and ``pitch`` (up / down). Unlike the
orbit camera it uses a perspective projection: things farther away look
smaller.

The body is a circle of :data:`BODY_RADIUS` on the floor. A move is only
accepted if that circle stays inside the room and out of every piece of
furniture (see :meth:`FurnitureLayout.can_stand`). When the full move is
blocked, the camera tries to move along X only and then along Y only, so
it slides along walls and furniture instead of stopping dead.
"""

from __future__ import annotations

from math import atan2, cos, hypot, radians, sin
from typing import TYPE_CHECKING, Optional, Tuple

import glm
import numpy as np
import pygame

if TYPE_CHECKING:
    from src.scene.furniture import FurnitureLayout


EYE_HEIGHT = 1.6  # metres above the floor
BODY_RADIUS = 0.25  # metres: how close the eyes can get to walls / furniture
WALK_SPEED = 1.4  # metres per second
RUN_SPEED = 2.8  # with Shift held
LOOK_SPEED = 0.004  # radians per pixel of mouse movement
FIELD_OF_VIEW = 70.0  # vertical, in degrees
NEAR_PLANE = 0.05  # metres: anything closer to the eye is cut away
FAR_PLANE = 200.0
_MAX_PITCH = radians(80)
_START_SEARCH_STEP = 0.1  # grid used to look for a free starting spot
_START_PITCH = radians(-15)  # looking slightly down when entering


class FirstPersonCamera:
    """Eye position and direction, perspective matrices, and movement."""

    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0  # 0 = looking along +X, counter-clockwise
        self.pitch = 0.0  # 0 = level, positive = looking up

    # --- Placement ---------------------------------------------------------

    def enter(self, layout: FurnitureLayout) -> None:
        """Put the camera where most of the room can be seen.

        The preferred spot is a third of the way back along the longer
        side of the room's bounding box, looking along that side, slightly
        down (so the floor is in view). That spot may be outside the floor
        (L-shaped rooms) or inside a piece of furniture, so the free spot
        closest to it is searched on a 10 cm grid.
        """
        min_x, min_y, max_x, max_y = layout.room.bounds
        cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
        if max_x - min_x >= max_y - min_y:
            direction, extent = (1.0, 0.0), max_x - min_x
        else:
            direction, extent = (0.0, 1.0), max_y - min_y
        want_x = cx - direction[0] * extent / 3
        want_y = cy - direction[1] * extent / 3
        candidates = [
            (x, y)
            for x in np.arange(min_x, max_x, _START_SEARCH_STEP)
            for y in np.arange(min_y, max_y, _START_SEARCH_STEP)
        ]
        candidates.sort(key=lambda p: hypot(p[0] - want_x, p[1] - want_y))
        start = next(
            (p for p in candidates if layout.can_stand(p[0], p[1], BODY_RADIUS)),
            (cx, cy),
        )
        self.x, self.y = float(start[0]), float(start[1])
        self.yaw = atan2(direction[1], direction[0])
        self.pitch = _START_PITCH

    # --- Input -------------------------------------------------------------

    def look(self, dx: float, dy: float) -> None:
        """Turn by a mouse movement of ``(dx, dy)`` pixels."""
        self.yaw -= dx * LOOK_SPEED  # mouse right = turn right (clockwise)
        self.pitch = max(-_MAX_PITCH, min(_MAX_PITCH, self.pitch - dy * LOOK_SPEED))

    def walk(
        self,
        forward: float,
        right: float,
        seconds: float,
        running: bool,
        layout: FurnitureLayout,
    ) -> None:
        """Move ``forward`` / ``right`` (each -1, 0 or 1) for ``seconds``.

        Movement is horizontal (looking up or down does not make you fly)
        and stopped by walls and furniture, sliding along them.
        """
        if forward == 0 and right == 0:
            return
        length = hypot(forward, right)
        speed = (RUN_SPEED if running else WALK_SPEED) * seconds / length
        # Forward is the yaw direction; right is 90 degrees clockwise of it.
        fx, fy = cos(self.yaw), sin(self.yaw)
        dx = (forward * fx + right * fy) * speed
        dy = (forward * fy - right * fx) * speed
        for step_x, step_y in ((dx, dy), (dx, 0.0), (0.0, dy)):
            x, y = self.x + step_x, self.y + step_y
            if layout.can_stand(x, y, BODY_RADIUS):
                self.x, self.y = x, y
                return

    # --- Matrices ----------------------------------------------------------

    @property
    def eye(self) -> Tuple[float, float, float]:
        return (self.x, self.y, EYE_HEIGHT)

    def forward(self) -> glm.dvec3:
        """Unit vector in the looking direction."""
        return glm.dvec3(
            cos(self.pitch) * cos(self.yaw),
            cos(self.pitch) * sin(self.yaw),
            sin(self.pitch),
        )

    def view_matrix(self) -> np.ndarray:
        """World -> camera space (camera looks down its -Z axis, Y up)."""
        eye = glm.dvec3(*self.eye)
        view = glm.lookAt(eye, eye + self.forward(), glm.dvec3(0.0, 0.0, 1.0))
        return np.array(view, dtype=np.float64)

    def projection_matrix(self, area: pygame.Rect) -> Optional[np.ndarray]:
        """Perspective projection for a view of the size of ``area``."""
        if area.width <= 0 or area.height <= 0:
            return None
        projection = glm.perspective(
            radians(FIELD_OF_VIEW), area.width / area.height, NEAR_PLANE, FAR_PLANE
        )
        return np.array(projection, dtype=np.float64)
