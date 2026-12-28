"""First-person camera: walking around the room at eye height.

The camera is the eyes of the room's :class:`Player` (the yellow circle
in the editor): it stands at the player's floor position with the eyes
:data:`EYE_HEIGHT` metres above the floor, looks in the player's ``yaw``
direction and tilts up / down with its own ``pitch``. Walking moves the
player, so back in the editor the circle is where the walk ended. Unlike
the orbit camera it uses a perspective projection: things farther away
look smaller.

The body is the player's collision circle. A move is only accepted if
that circle stays inside the room and out of every piece of furniture
(see :meth:`FurnitureLayout.can_stand`). When the full move is blocked,
the camera tries to move along X only and then along Y only, so it slides
along walls and furniture instead of stopping dead.
"""

from __future__ import annotations

from math import cos, hypot, radians, sin
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import glm
import numpy as np
import pygame

if __package__ and __package__.startswith("src."):
    from ..scene.furniture import Player
else:
    from scene.furniture import Player

if TYPE_CHECKING:
    from src.scene.doors import InteriorDoor
    from src.scene.furniture import FurnitureLayout
    from src.scene.luminaires import PlacedLight


EYE_HEIGHT = 1.6  # metres above the floor
WALK_SPEED = 1.4  # metres per second
RUN_SPEED = 2.8  # with Shift held
LOOK_SPEED = 0.004  # radians per pixel of mouse movement
FIELD_OF_VIEW = 70.0  # vertical, in degrees
NEAR_PLANE = 0.05  # metres: anything closer to the eye is cut away
FAR_PLANE = 200.0
_HANDLE_REACH = 0.08  # from the middle of a door's leaf to its handles
_MAX_PITCH = radians(80)
_START_PITCH = radians(-15)  # looking slightly down when entering


class FirstPersonCamera:
    """The player's eyes: perspective matrices, looking and walking."""

    def __init__(self) -> None:
        self.player = Player()  # replaced by the room's player in enter()
        self.pitch = 0.0  # 0 = level, positive = looking up

    def enter(self, layout: FurnitureLayout) -> None:
        """Look through the eyes of the room's player, slightly down (so the
        floor is in view). The position is wherever the player is."""
        self.player = layout.player
        self.pitch = _START_PITCH

    # --- Input -------------------------------------------------------------

    def look(self, dx: float, dy: float) -> None:
        """Turn by a mouse movement of ``(dx, dy)`` pixels."""
        self.player.yaw -= dx * LOOK_SPEED  # mouse right = turn right (clockwise)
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
        and stopped by walls, furniture and the leaves of the doors, sliding
        along them.
        """
        if forward == 0 and right == 0:
            return
        player = self.player
        length = hypot(forward, right)
        speed = (RUN_SPEED if running else WALK_SPEED) * seconds / length
        # Forward is the yaw direction; right is 90 degrees clockwise of it.
        fx, fy = cos(player.yaw), sin(player.yaw)
        dx = (forward * fx + right * fy) * speed
        dy = (forward * fy - right * fx) * speed
        for step_x, step_y in ((dx, dy), (dx, 0.0), (0.0, dy)):
            x, y = player.x + step_x, player.y + step_y
            if layout.can_stand(x, y, player.radius) and not layout.doors.block(
                player.x, player.y, x, y
            ):
                player.x, player.y = x, y
                return

    # --- Pointing at a light or a door -------------------------------------------------

    def ray(self, pos: Tuple[int, int], area: pygame.Rect) -> Optional[np.ndarray]:
        """Unit vector from the eyes through the window pixel ``pos``."""
        projection = self.projection_matrix(area)
        if projection is None:
            return None
        x = 2.0 * (pos[0] + 0.5 - area.left) / area.width - 1.0
        y = 1.0 - 2.0 * (pos[1] + 0.5 - area.top) / area.height
        camera_ray = np.array((x / projection[0, 0], y / projection[1, 1], -1.0))
        world = self.view_matrix()[:3, :3].T @ camera_ray
        return world / np.linalg.norm(world)

    def light_at(
        self,
        pos: Tuple[int, int],
        area: pygame.Rect,
        lights: Sequence[PlacedLight],
        surface: Optional[Sequence[float]] = None,
    ) -> Optional[PlacedLight]:
        """The nearest light under the pixel ``pos`` (its picking box).

        ``surface``: the world point seen at that pixel, so that lights
        behind a wall or a piece of furniture are not reached."""
        ray = self.ray(pos, area)
        if ray is None:
            return None
        eye = np.asarray(self.eye)
        limit = np.inf if surface is None else np.linalg.norm(np.asarray(surface) - eye) + 0.01
        nearest = None
        for light in lights:
            corners = np.asarray(light.box_corners())
            distance = _ray_box(eye, ray, corners.min(axis=0), corners.max(axis=0))
            if distance is not None and distance < limit:
                nearest, limit = light, distance
        return nearest

    def door_at(
        self,
        pos: Tuple[int, int],
        area: pygame.Rect,
        doors: Sequence[InteriorDoor],
        surface: Optional[Sequence[float]] = None,
    ) -> Optional[InteriorDoor]:
        """The nearest door whose leaf is under the pixel ``pos``;
        ``surface`` as in :meth:`light_at`."""
        ray = self.ray(pos, area)
        if ray is None:
            return None
        eye = np.asarray(self.eye)
        limit = np.inf if surface is None else np.linalg.norm(np.asarray(surface) - eye) + 0.01
        nearest = None
        for door in doors:
            if not door.has_leaf:
                continue
            # Seen from the leaf: x along it, y across, both from the hinge.
            x, y, angle = door.pose(door.openness)
            c, s = cos(angle), sin(angle)
            turn = np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)))
            distance = _ray_box(
                turn @ (eye - (x, y, 0.0)),
                turn @ ray,
                np.array((0.0, -_HANDLE_REACH, door.bottom)),
                np.array((door.width, _HANDLE_REACH, door.top)),
            )
            if distance is not None and distance < limit:
                nearest, limit = door, distance
        return nearest

    # --- Matrices ----------------------------------------------------------

    @property
    def eye(self) -> Tuple[float, float, float]:
        return (self.player.x, self.player.y, EYE_HEIGHT)

    def forward(self) -> glm.dvec3:
        """Unit vector in the looking direction."""
        yaw = self.player.yaw
        return glm.dvec3(
            cos(self.pitch) * cos(yaw),
            cos(self.pitch) * sin(yaw),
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


def _ray_box(
    origin: np.ndarray, ray: np.ndarray, low: np.ndarray, high: np.ndarray
) -> Optional[float]:
    """Distance at which ``ray`` enters the box (0 from inside), or ``None``."""
    safe = np.where(np.abs(ray) < 1e-12, 1e-12, ray)
    a, b = (low - origin) / safe, (high - origin) / safe
    enter, leave = np.minimum(a, b).max(), np.maximum(a, b).min()
    return float(max(enter, 0.0)) if leave >= max(enter, 0.0) else None
