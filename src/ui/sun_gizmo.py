"""The sun in the editor: its path over the house, dragged with the mouse.

Two handles, each one an angle of ``scene.sun.SunSettings``:

* the ball on the ring around the house: the side the sun comes from;
* the sun, at the top of its path (noon): how high it gets.

Drawn with Pygame over the 3D view, with the editor camera's projection, so
the handles are never hidden by a wall.
"""

from __future__ import annotations

from math import atan2, cos, hypot, pi, radians, sin
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
import pygame

from .camera import OrbitCamera

if __package__ and __package__.startswith("src."):
    from ..scene.sun import INCLINATION_LIMITS, SUNRISE_HOUR, SUNSET_HOUR
else:
    from scene.sun import INCLINATION_LIMITS, SUNRISE_HOUR, SUNSET_HOUR

if TYPE_CHECKING:
    from src.room_input import RoomPlan
    from src.scene.sun import SunSettings

SUN_COLOR = (255, 205, 80)
RING_COLOR = (120, 132, 150)
TEXT_COLOR = (232, 236, 242)
SHADOW_COLOR = (16, 19, 26)
_SUN_RADIUS = 13  # pixels
_BALL_RADIUS = 9
_GRAB_MARGIN = 6
_RING_SCALE = 1.15  # just outside the house's corners


class SunGizmo:
    """Draws the sun's path and turns drags into angles."""

    def __init__(self) -> None:
        self.visible = False
        self._drag: Optional[str] = None  # "side" or "inclination"

    # --- Geometry ------------------------------------------------------------

    @staticmethod
    def _sphere(room: RoomPlan) -> Tuple[np.ndarray, float]:
        """Centre (on the floor) and radius of the dome the sun moves on."""
        outer = room.outer_array
        low, high = outer.min(axis=0), outer.max(axis=0)
        radius = float(np.linalg.norm(high - low)) / 2 * _RING_SCALE
        return np.array((*(low + high) / 2, 0.0)), radius

    def fit_points(self, room: RoomPlan) -> List[Tuple[float, float, float]]:
        """Points of the whole dome, for the camera to fit. The whole one, not
        only the path, so that the view does not move during a drag."""
        centre, radius = self._sphere(room)
        dome = [
            (cos(a) * cos(h), sin(a) * cos(h), sin(h))
            for a in np.linspace(0, 2 * pi, 24, endpoint=False)
            for h in np.radians((0, 30, 60, 90))
        ]
        return [tuple(point) for point in (centre + radius * np.array(dome)).tolist()]

    def _project(self, camera: OrbitCamera, room: RoomPlan, directions) -> Optional[np.ndarray]:
        """Pixels of the dome's points in these ``directions``."""
        centre, radius = self._sphere(room)
        projected = camera.project_array(centre + radius * np.asarray(directions, dtype=float))
        return None if projected is None else projected[0]

    def _handles(self, camera, room, sun) -> Optional[np.ndarray]:
        """Pixels of the sun and of the ball on the ring."""
        return self._project(
            camera, room, (sun.direction_at(12), (cos(sun.side), sin(sun.side), 0.0))
        )

    # --- Mouse ---------------------------------------------------------------

    def press(self, pos, camera: OrbitCamera, room: RoomPlan, sun: SunSettings) -> bool:
        """Start dragging the handle under ``pos``; ``False`` if there is none."""
        handles = self._handles(camera, room, sun) if self.visible else None
        if handles is None:
            return False
        for name, point, radius in zip(
            ("inclination", "side"), handles, (_SUN_RADIUS, _BALL_RADIUS)
        ):
            if hypot(pos[0] - point[0], pos[1] - point[1]) <= radius + _GRAB_MARGIN:
                self._drag = name
                return True
        return False

    def move(self, pos, camera: OrbitCamera, room: RoomPlan, sun: SunSettings) -> None:
        """Put the dragged handle as near the mouse as it can go."""
        if self._drag == "side":
            floor = camera.screen_to_floor(pos)
            if floor is not None:
                centre, _ = self._sphere(room)
                sun.side = atan2(floor[1] - centre[1], floor[0] - centre[0])
        elif self._drag == "inclination":
            low, high = INCLINATION_LIMITS
            angles = np.arange(low, high + 0.5)
            heights = np.radians(angles)
            points = self._project(
                camera,
                room,
                np.column_stack(
                    (cos(sun.side) * np.cos(heights), sin(sun.side) * np.cos(heights), np.sin(heights))
                ),
            )
            if points is None:
                return
            # From some views two heights fall on the same pixel: the small
            # second term keeps the one closer to where the sun already was.
            cost = ((points - pos) ** 2).sum(axis=1) + (0.5 * (angles - sun.inclination_deg)) ** 2
            sun.set_inclination(float(angles[int(cost.argmin())]))

    def release(self) -> None:
        self._drag = None

    # --- Drawing -------------------------------------------------------------

    def draw(self, screen, area: pygame.Rect, camera, room: RoomPlan, sun: SunSettings, font) -> None:
        if not self.visible:
            return
        turn = np.linspace(0, 2 * pi, 73)
        ring = self._project(camera, room, np.column_stack((np.cos(turn), np.sin(turn), 0 * turn)))
        if ring is None:
            return
        hours = np.linspace(SUNRISE_HOUR, SUNSET_HOUR, 49)
        path = self._project(camera, room, [sun.direction_at(h) for h in hours])
        top, ball = self._handles(camera, room, sun)
        centre = self._project(camera, room, [(0.0, 0.0, 0.0)])[0]

        previous_clip = screen.get_clip()
        screen.set_clip(area)
        pygame.draw.lines(screen, RING_COLOR, True, ring, 2)
        pygame.draw.line(screen, RING_COLOR, centre, ball, 2)
        pygame.draw.lines(screen, SUN_COLOR, False, path, 3)
        # The hours along the path (the noon one is the sun itself).
        for hour in range(SUNRISE_HOUR, SUNSET_HOUR + 1):
            if hour == 12:
                continue
            x, y = path[(hour - SUNRISE_HOUR) * 4]
            pygame.draw.circle(screen, SUN_COLOR, (x, y), 4)
            if hour % 3 == 0:
                self._label(screen, font, "{}h".format(hour), (x, y - 14))
        self._handle(screen, ball, _BALL_RADIUS, TEXT_COLOR, self._drag == "side")
        for ray in range(8):
            dx, dy = cos(radians(45 * ray)), sin(radians(45 * ray))
            pygame.draw.line(
                screen,
                SUN_COLOR,
                (top[0] + dx * (_SUN_RADIUS + 3), top[1] + dy * (_SUN_RADIUS + 3)),
                (top[0] + dx * (_SUN_RADIUS + 9), top[1] + dy * (_SUN_RADIUS + 9)),
                3,
            )
        self._handle(screen, top, _SUN_RADIUS, SUN_COLOR, self._drag == "inclination")
        self._label(
            screen, font, "12h: {:.0f}°".format(sun.inclination_deg), (top[0], top[1] - 32)
        )
        self._label(
            screen,
            font,
            "Arrasta o sol: inclinação     Arrasta a bola branca: direção",
            (area.centerx, area.top + 16),
        )
        screen.set_clip(previous_clip)

    @staticmethod
    def _handle(screen, point, radius: int, color, active: bool) -> None:
        pygame.draw.circle(screen, SHADOW_COLOR, point, radius + 2)
        pygame.draw.circle(screen, TEXT_COLOR if active else color, point, radius)

    @staticmethod
    def _label(screen, font, text: str, centre) -> None:
        image = font.render(text, True, TEXT_COLOR)
        rect = image.get_rect(center=(round(centre[0]), round(centre[1])))
        pygame.draw.rect(screen, (*SHADOW_COLOR, 190), rect.inflate(10, 6), border_radius=5)
        screen.blit(image, rect)
