"""The clock of the first-person view: the hour and where the sun is.

A box in the top-right corner of the 3D view with an analogue clock and a
small plan of the house (the sun on the side it shines from, the windows in
blue and the person). Information only: Q / E change the hour, and the
sun's path is set in the editor (``ui.sun_gizmo``).
"""

from __future__ import annotations

from math import cos, pi, sin
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy as np
import pygame

from .lux_legend import (
    BOX_COLOR,
    BUTTON_COLOR,
    PADDING,
    SUBTITLE_COLOR,
    TEXT_COLOR,
    WARNING_COLOR,
    lux_text,
)

if TYPE_CHECKING:
    from src.room_input import RoomPlan
    from src.scene.furniture import Player
    from src.scene.sun import SunSettings

SUN_COLOR = (255, 205, 80)
WINDOW_COLOR = (110, 180, 240)
PLAYER_COLOR = (240, 200, 60)
DAY_FACE_COLOR = (92, 142, 196)
NIGHT_FACE_COLOR = (30, 36, 62)
_WIDTH = 236
_DIAL_RADIUS = 38


class SunPanel:
    """Draws the box."""

    def __init__(self) -> None:
        self.time_font = pygame.font.Font(None, 26)
        self.body_font = pygame.font.Font(None, 18)

    def draw(
        self,
        screen: pygame.Surface,
        area: pygame.Rect,
        sun: SunSettings,
        daylight: Optional[Any],
        room: RoomPlan,
        player: Player,
    ) -> None:
        """Draw the box inside ``area`` (nothing if it does not fit).

        ``daylight`` is the frame's ``rendering.daylight.Daylight``."""
        notes = self._notes(sun, daylight, room)
        line_height = self.body_font.get_linesize() + 2
        height = 2 * PADDING + 2 * _DIAL_RADIUS + 44 + line_height * len(notes)
        box = pygame.Rect(area.right - 12 - _WIDTH, area.top + 12, _WIDTH, height)
        if box.left < area.left or box.bottom > area.bottom:
            return
        pygame.draw.rect(screen, BOX_COLOR, box, border_radius=8)

        left, centre_y = box.left + PADDING, box.top + PADDING + 8 + _DIAL_RADIUS
        self._draw_clock(screen, (left + _DIAL_RADIUS + 10, centre_y), sun)
        self._draw_plan(screen, (box.right - PADDING - _DIAL_RADIUS - 14, centre_y), sun, room, player)
        top = centre_y + _DIAL_RADIUS + 34
        for text, color in notes:
            screen.blit(self.body_font.render(text, True, color), (left, top))
            top += line_height

    # --- Pieces --------------------------------------------------------------

    def _notes(self, sun, daylight, room) -> List[Tuple[str, Tuple[int, int, int]]]:
        altitude = sun.altitude_deg
        where = ", sol a {:.0f}° de altura".format(altitude) if altitude > 0 else ""
        notes = [("{}{}".format(sun.sky_state.capitalize(), where), SUBTITLE_COLOR)]
        if not room.openings:
            notes.append(("Sala sem janelas: não entra sol", WARNING_COLOR))
        elif daylight is not None:
            notes.append(
                ("Luz natural média: ~{} lx".format(lux_text(daylight.indoor_lx)), SUBTITLE_COLOR)
            )
        notes.append(("Q / E: mudar a hora", SUBTITLE_COLOR))
        return notes

    def _draw_clock(self, screen, centre: Tuple[int, int], sun: SunSettings) -> None:
        x, y = centre
        face = DAY_FACE_COLOR if sun.altitude_deg > 0 else NIGHT_FACE_COLOR
        pygame.draw.circle(screen, face, centre, _DIAL_RADIUS)
        pygame.draw.circle(screen, TEXT_COLOR, centre, _DIAL_RADIUS, 2)

        def tip(turns: float, length: float) -> Tuple[float, float]:
            """``turns`` of a full circle, clockwise from the top."""
            angle = 2 * pi * turns
            return (x + length * sin(angle), y - length * cos(angle))

        for mark in range(12):
            inner = _DIAL_RADIUS - (9 if mark % 3 == 0 else 6)
            pygame.draw.line(screen, TEXT_COLOR, tip(mark / 12, inner), tip(mark / 12, _DIAL_RADIUS - 3))
        pygame.draw.line(screen, TEXT_COLOR, centre, tip(sun.hour / 12, _DIAL_RADIUS * 0.5), 4)
        pygame.draw.line(screen, TEXT_COLOR, centre, tip(0, _DIAL_RADIUS * 0.72), 2)
        pygame.draw.circle(screen, TEXT_COLOR, centre, 3)
        label = self.time_font.render("{:02d}:00".format(sun.hour), True, TEXT_COLOR)
        screen.blit(label, label.get_rect(midtop=(x, y + _DIAL_RADIUS + 7)))

    def _draw_plan(self, screen, centre, sun: SunSettings, room: RoomPlan, player: Player) -> None:
        """The house from above (+Y up, as in the DXF) inside a compass."""
        x, y = centre
        pygame.draw.circle(screen, BUTTON_COLOR, centre, _DIAL_RADIUS + 4, 1)
        min_x, min_y, max_x, max_y = room.bounds
        middle = np.array(((min_x + max_x) / 2, (min_y + max_y) / 2))
        scale = (_DIAL_RADIUS - 9) / (np.hypot(max_x - min_x, max_y - min_y) / 2)

        def to_screen(point) -> Tuple[float, float]:
            dx, dy = (np.asarray(point) - middle) * scale
            return (x + dx, y - dy)

        def around(dx: float, dy: float, distance: float) -> Tuple[float, float]:
            length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
            return (x + dx / length * distance, y - dy / length * distance)

        pygame.draw.polygon(screen, SUBTITLE_COLOR, [to_screen(p) for p in room.vertices], 1)
        for window in room.windows:
            wall = room.walls[window.wall_index]
            ends = [to_screen(wall.point_at(s)) for s in (window.start, window.end)]
            pygame.draw.line(screen, WINDOW_COLOR, *ends, 3)
        person = to_screen((player.x, player.y))
        pygame.draw.circle(screen, PLAYER_COLOR, person, 3)
        looking = (person[0] + 8 * cos(player.yaw), person[1] - 8 * sin(player.yaw))
        pygame.draw.line(screen, PLAYER_COLOR, person, looking)

        if sun.altitude_deg > 0:
            dx, dy, _ = sun.direction
            pygame.draw.line(
                screen, SUN_COLOR, around(dx, dy, _DIAL_RADIUS), around(dx, dy, _DIAL_RADIUS - 12), 2
            )
            pygame.draw.circle(screen, SUN_COLOR, around(dx, dy, _DIAL_RADIUS + 4), 6)
