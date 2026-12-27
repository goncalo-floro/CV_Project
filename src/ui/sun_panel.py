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

from . import theme
from .lux_legend import lux_text
from .theme import px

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
        dial, padding = px(_DIAL_RADIUS), px(10)
        width = min(px(_WIDTH), area.width - 2 * px(12))
        notes = [
            (line, color)
            for text, color in self._notes(sun, daylight, room)
            for line in theme.wrap(text, "small", width - 2 * padding)
        ]
        line_height = theme.font("small").get_linesize()
        height = 2 * padding + 2 * dial + px(46) + line_height * len(notes)
        box = pygame.Rect(area.right - px(12) - width, area.top + px(12), width, height)
        if width < 4 * dial + px(50) or box.bottom > area.bottom:
            return
        theme.box(screen, box, theme.OVERLAY_COLOR, 8)

        centre_y = box.top + padding + px(8) + dial
        self._draw_clock(screen, (box.left + padding + dial + px(10), centre_y), dial, sun)
        self._draw_plan(
            screen, (box.right - padding - dial - px(14), centre_y), dial, sun, room, player
        )
        top = box.bottom - padding - line_height * len(notes)
        for text, color in notes:
            theme.text(screen, text, "small", color, topleft=(box.left + padding, top))
            top += line_height

    # --- Pieces --------------------------------------------------------------

    def _notes(self, sun, daylight, room) -> List[Tuple[str, Tuple[int, int, int]]]:
        altitude = sun.altitude_deg
        where = ", sol a {:.0f}° de altura".format(altitude) if altitude > 0 else ""
        notes = [("{}{}".format(sun.sky_state.capitalize(), where), theme.MUTED_COLOR)]
        if not room.windows:
            notes.append(("Sala sem janelas: não entra sol", theme.HIGHLIGHT_COLOR))
        elif daylight is not None:
            notes.append(
                ("Luz natural média: ~{} lx".format(lux_text(daylight.indoor_lx)), theme.MUTED_COLOR)
            )
        notes.append(("Q / E: mudar a hora", theme.MUTED_COLOR))
        return notes

    def _draw_clock(self, screen, centre: Tuple[int, int], dial: int, sun: SunSettings) -> None:
        x, y = centre
        face = DAY_FACE_COLOR if sun.altitude_deg > 0 else NIGHT_FACE_COLOR
        pygame.draw.circle(screen, face, centre, dial)
        pygame.draw.circle(screen, theme.TEXT_COLOR, centre, dial, 2)

        def tip(turns: float, length: float) -> Tuple[float, float]:
            """``turns`` of a full circle, clockwise from the top."""
            angle = 2 * pi * turns
            return (x + length * sin(angle), y - length * cos(angle))

        for mark in range(12):
            inner = dial - px(9 if mark % 3 == 0 else 6)
            pygame.draw.line(screen, theme.TEXT_COLOR, tip(mark / 12, inner), tip(mark / 12, dial - 3))
        pygame.draw.line(screen, theme.TEXT_COLOR, centre, tip(sun.hour / 12, dial * 0.5), px(4))
        pygame.draw.line(screen, theme.TEXT_COLOR, centre, tip(sun.hour % 1, dial * 0.72), px(2))
        pygame.draw.circle(screen, theme.TEXT_COLOR, centre, px(3))
        theme.text(
            screen,
            sun.clock,
            "title",
            theme.TEXT_COLOR,
            midtop=(x, y + dial + px(5)),
        )

    def _draw_plan(
        self, screen, centre, dial: int, sun: SunSettings, room: RoomPlan, player: Player
    ) -> None:
        """The house from above (+Y up, as in the DXF) inside a compass."""
        x, y = centre
        pygame.draw.circle(screen, theme.OFF_COLOR, centre, dial + px(4), 1)
        min_x, min_y, max_x, max_y = room.bounds
        middle = np.array(((min_x + max_x) / 2, (min_y + max_y) / 2))
        scale = (dial - px(9)) / (np.hypot(max_x - min_x, max_y - min_y) / 2)

        def to_screen(point) -> Tuple[float, float]:
            dx, dy = (np.asarray(point) - middle) * scale
            return (x + dx, y - dy)

        def around(dx: float, dy: float, distance: float) -> Tuple[float, float]:
            length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
            return (x + dx / length * distance, y - dy / length * distance)

        pygame.draw.polygon(screen, theme.MUTED_COLOR, [to_screen(p) for p in room.vertices], 1)
        for window in room.windows:
            wall = room.walls[window.wall_index]
            ends = [to_screen(wall.point_at(s)) for s in (window.start, window.end)]
            pygame.draw.line(screen, WINDOW_COLOR, *ends, px(3))
        person = to_screen((player.x, player.y))
        pygame.draw.circle(screen, PLAYER_COLOR, person, px(3))
        looking = (person[0] + px(8) * cos(player.yaw), person[1] - px(8) * sin(player.yaw))
        pygame.draw.line(screen, PLAYER_COLOR, person, looking)

        if sun.altitude_deg > 0:
            dx, dy, _ = sun.direction
            pygame.draw.line(
                screen, SUN_COLOR, around(dx, dy, dial), around(dx, dy, dial - px(12)), 2
            )
            pygame.draw.circle(screen, SUN_COLOR, around(dx, dy, dial + px(4)), px(6))
