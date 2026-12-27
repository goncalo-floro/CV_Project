"""Look of the 2D interface: colours, fonts, sizes and small widgets.

Every size in the interface is written for a 1440 x 820 window and passed
through :func:`px`, which multiplies it by the current scale. The scale
follows the window size (:func:`set_window_size`, called once per layout),
so text and buttons grow on large windows and shrink on small ones.

Pygame's own rounded rectangles and circles have jagged edges, so shapes
and icons are drawn four times larger, reduced and cached.
"""

from __future__ import annotations

import os
from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pygame

Color = Tuple[int, ...]

# Colours as (red, green, blue), 0-255: warm darks, linen, terracotta, brass
# and sage, like the materials of a room.
BACKGROUND_COLOR = (27, 24, 22)
SURFACE_COLOR = (38, 34, 31)
CARD_COLOR = (52, 47, 42)
CARD_HOVER_COLOR = (69, 62, 55)
TILE_COLOR = (88, 79, 70)  # behind the thumbnails
OVERLAY_COLOR = (24, 21, 19, 225)  # boxes laid over the 3D view
TEXT_COLOR = (244, 238, 229)
MUTED_COLOR = (184, 172, 157)
DISABLED_COLOR = (128, 118, 106)
ACCENT_COLOR = (176, 88, 56)
ACCENT_HOVER_COLOR = (196, 104, 70)
HIGHLIGHT_COLOR = (238, 190, 92)  # selection and notes
LUX_COLOR = (138, 100, 32)
LUX_HOVER_COLOR = (160, 118, 42)
DANGER_COLOR = (140, 46, 48)
DANGER_HOVER_COLOR = (172, 60, 62)
WARNING_COLOR = (104, 77, 25)
ERROR_TEXT_COLOR = (240, 120, 120)
ON_COLOR = (136, 176, 112)
OFF_COLOR = (104, 94, 84)

# Button styles: (colour, colour under the mouse).
NEUTRAL = (CARD_COLOR, CARD_HOVER_COLOR)
PRIMARY = (ACCENT_COLOR, ACCENT_HOVER_COLOR)
ACTIVE = (LUX_COLOR, LUX_HOVER_COLOR)
DANGER = (DANGER_COLOR, DANGER_HOVER_COLOR)

# Fonts: name -> (size, bold).
_FONTS = {
    "title": (18, True),
    "heading": (15, True),
    "body": (14, False),
    "strong": (14, True),
    "small": (12, False),
}
_REFERENCE_SIZE = (1440, 820)
_MIN_SCALE, _MAX_SCALE = 0.85, 2.0
_SMOOTH = 4  # shapes are drawn this many times larger, then reduced

_scale = 1.0
_hot = False  # whether something clickable was under the mouse this frame
_cursor = pygame.SYSTEM_CURSOR_ARROW


# --- Scale and fonts -------------------------------------------------------


def set_window_size(size: Tuple[int, int]) -> None:
    """Choose the interface scale for a window of ``size``.

    In steps of 0.05, so that resizing does not create fonts and shapes
    for every single pixel.
    """
    global _scale
    fit = min(size[0] / _REFERENCE_SIZE[0], size[1] / _REFERENCE_SIZE[1])
    _scale = round(max(_MIN_SCALE, min(_MAX_SCALE, fit)) * 20) / 20


def px(size: float) -> int:
    """``size`` (for the reference window) in pixels of the current window."""
    return max(1, round(size * _scale))


def font(name: str) -> pygame.font.Font:
    """One of ``_FONTS`` at the current scale."""
    size, bold = _FONTS[name]
    return _load_font(px(size), bold)


@lru_cache(maxsize=64)
def _load_font(size: int, bold: bool) -> pygame.font.Font:
    path = _font_path(bold)
    # Pygame's built-in font looks smaller than the others at the same size.
    return pygame.font.Font(path, size if path else round(size * 1.4))


@lru_cache(maxsize=2)
def _font_path(bold: bool) -> Optional[str]:
    """Segoe UI on Windows, a usual sans-serif elsewhere, or ``None``."""
    # By file: ``match_font("segoeui")`` may answer with the light variant.
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    segoe = windows / ("seguisb.ttf" if bold else "segoeui.ttf")
    if segoe.is_file():
        return str(segoe)
    return pygame.font.match_font(
        "notosans,dejavusans,liberationsans,helveticaneue,arial", bold=bold
    )


# --- Text ------------------------------------------------------------------


def text(
    screen: pygame.Surface, content: str, name: str, color: Color, **anchor
) -> pygame.Rect:
    """Draw one line; ``anchor`` places it (``midleft=...``, ``center=...``)."""
    image = font(name).render(content, True, color)
    return screen.blit(image, image.get_rect(**anchor))


def fit(content: str, name: str, width: int) -> str:
    """``content`` cut short with "…" so it fits in ``width`` pixels."""
    measure = font(name).size
    if measure(content)[0] <= width:
        return content
    while content and measure(content + "…")[0] > width:
        content = content[:-1]
    return content + "…" if content else ""


def wrap(content: str, name: str, width: int, indent: str = "") -> List[str]:
    """Split into lines of at most ``width`` pixels, at the spaces;
    ``indent`` starts every line but the first."""
    measure = font(name).size
    lines: List[str] = []
    line = ""
    for word in content.split():
        candidate = "{} {}".format(line, word) if line else word
        if line and measure(candidate)[0] > width:
            lines.append(line)
            line = indent + word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


# --- Mouse -----------------------------------------------------------------


def hovered(rect: pygame.Rect, clip: Optional[pygame.Rect] = None) -> bool:
    """Whether the mouse is over ``rect`` (and inside ``clip``, for items of
    a scrolled list). Never while the first-person view has the mouse."""
    global _hot
    if not pygame.mouse.get_visible():
        return False
    pos = pygame.mouse.get_pos()
    inside = rect.collidepoint(pos) and (clip is None or clip.collidepoint(pos))
    _hot = _hot or inside
    return inside


def update_cursor() -> None:
    """End of the frame: a hand if something clickable is under the mouse."""
    global _hot, _cursor
    wanted = pygame.SYSTEM_CURSOR_HAND if _hot else pygame.SYSTEM_CURSOR_ARROW
    _hot = False
    if wanted != _cursor:
        _cursor = wanted
        pygame.mouse.set_cursor(wanted)


# --- Shapes ----------------------------------------------------------------


def _canvas(size: int, color: Color) -> pygame.Surface:
    """Large transparent surface; already ``color``, so that reducing it
    does not darken the edges."""
    surface = pygame.Surface((size * _SMOOTH, size * _SMOOTH), pygame.SRCALPHA)
    surface.fill((*color[:3], 0))
    return surface


@lru_cache(maxsize=256)
def _disc(radius: int, color: Color) -> pygame.Surface:
    big = _canvas(2 * radius, color)
    centre = radius * _SMOOTH
    pygame.draw.circle(big, color, (centre, centre), centre)
    return pygame.transform.smoothscale(big, (2 * radius, 2 * radius))


@lru_cache(maxsize=32)
def _outside_disc(radius: int, color: Color) -> pygame.Surface:
    big = _canvas(2 * radius, color)
    big.fill(color)
    centre = radius * _SMOOTH
    pygame.draw.circle(big, (*color[:3], 0), (centre, centre), centre)
    return pygame.transform.smoothscale(big, (2 * radius, 2 * radius))


def _blit_corners(screen, rect: pygame.Rect, image: pygame.Surface, r: int) -> None:
    for x, u in ((rect.left, 0), (rect.right - r, r)):
        for y, v in ((rect.top, 0), (rect.bottom - r, r)):
            screen.blit(image, (x, y), (u, v, r, r))


def box(screen: pygame.Surface, rect: pygame.Rect, color: Color, radius: float = 8) -> None:
    """Filled rectangle with smooth round corners (``radius`` is scaled)."""
    if rect.width <= 0 or rect.height <= 0:
        return
    r = min(px(radius), rect.width // 2, rect.height // 2)
    if r < 1:
        screen.fill(color, rect)
        return
    screen.fill(color, (rect.left + r, rect.top, rect.width - 2 * r, rect.height))
    screen.fill(color, (rect.left, rect.top + r, r, rect.height - 2 * r))
    screen.fill(color, (rect.right - r, rect.top + r, r, rect.height - 2 * r))
    _blit_corners(screen, rect, _disc(r, tuple(color)), r)


def round_corners(
    screen: pygame.Surface, rect: pygame.Rect, color: Color, radius: float
) -> None:
    """Paint ``color`` outside the round corners of ``rect`` (for the 3D view)."""
    r = min(px(radius), rect.width // 2, rect.height // 2)
    if r >= 1:
        _blit_corners(screen, rect, _outside_disc(r, tuple(color)), r)


# --- Widgets ---------------------------------------------------------------


def button(
    screen: pygame.Surface,
    rect: pygame.Rect,
    label: str,
    style: Tuple[Color, Color] = NEUTRAL,
    icon_name: Optional[str] = None,
    enabled: bool = True,
    clip: Optional[pygame.Rect] = None,
) -> bool:
    """Draw a button (icon, label or both); returns whether the mouse is on it."""
    over = enabled and hovered(rect, clip)
    box(screen, rect, style[1] if over else style[0], 8)
    color = TEXT_COLOR if enabled else DISABLED_COLOR
    size = px(18) if icon_name else 0
    gap = px(7) if icon_name and label else 0
    label = fit(label, "body", rect.width - size - gap - px(8)) if label else ""
    left = rect.centerx - (size + gap + font("body").size(label)[0]) // 2
    if icon_name:
        screen.blit(icon(icon_name, size, color), (left, rect.centery - size // 2))
    if label:
        text(screen, label, "body", color, midleft=(left + size + gap, rect.centery))
    return over


def button_width(label: str) -> int:
    """Width of a header button with an icon and ``label``."""
    return px(18) + px(7) + font("body").size(label)[0] + 2 * px(12)


def switch(screen: pygame.Surface, right: int, centre_y: int, on: bool) -> None:
    """Small on / off switch ending at ``right`` (knob right = on)."""
    width, height = px(30), px(16)
    track = pygame.Rect(right - width, centre_y - height // 2, width, height)
    box(screen, track, ON_COLOR if on else OFF_COLOR, 16)
    gap = max(2, px(2))
    radius = height // 2 - gap
    left = track.right - gap - 2 * radius if on else track.left + gap
    screen.blit(_disc(radius, TEXT_COLOR), (left, track.centery - radius))


def scrollbar(screen: pygame.Surface, area: pygame.Rect, content: int, scroll: int) -> None:
    """Thin bar at the right of ``area``: its length is the visible part of
    ``content`` (pixels), its position how far down the list is."""
    overflow = content - area.height
    if overflow <= 0 or area.height <= 0:
        return
    height = min(area.height, max(px(24), area.height * area.height // content))
    top = area.top + (area.height - height) * scroll // overflow
    width = px(4)
    box(screen, pygame.Rect(area.right - width, top, width, height), OFF_COLOR, 2)


# --- Icons -----------------------------------------------------------------


@lru_cache(maxsize=128)
def icon(name: str, size: int, color: Color) -> pygame.Surface:
    """A line icon, described on a 24 x 24 grid."""
    big = _canvas(size, color)
    unit = size * _SMOOTH / 24
    width = max(1, round(2 * unit))

    def line(*points: Tuple[float, float]) -> None:
        scaled = [(x * unit, y * unit) for x, y in points]
        for start, end in zip(scaled, scaled[1:]):
            pygame.draw.line(big, color, start, end, width)
        for point in scaled:  # round ends and joints
            pygame.draw.circle(big, color, point, width / 2)

    def circle(x: float, y: float, radius: float) -> None:
        pygame.draw.circle(big, color, (x * unit, y * unit), radius * unit, width)

    if name == "open":
        line((3, 19), (3, 5), (9, 5), (11, 8), (21, 8), (21, 19), (3, 19))
    elif name == "lux":
        circle(12, 12, 5)
        for index in range(8):
            x, y = cos(index * pi / 4), sin(index * pi / 4)
            line((12 + 8 * x, 12 + 8 * y), (12 + 10 * x, 12 + 10 * y))
    elif name == "sun":  # over the horizon, unlike the lamp of "lux"
        line((3, 19), (21, 19))
        line(*((12 + 5 * cos(k * pi / 8), 19 - 5 * sin(k * pi / 8)) for k in range(9)))
        for index in range(5):
            x, y = cos(index * pi / 4), -sin(index * pi / 4)
            if y < -0.1:
                line((12 + 8 * x, 19 + 8 * y), (12 + 11 * x, 19 + 11 * y))
    elif name == "person":
        circle(12, 7, 4.5)
        line((4, 21), (5, 17), (8, 15), (16, 15), (19, 17), (20, 21))
    elif name == "back":
        line((20, 12), (4, 12))
        line((11, 5), (4, 12), (11, 19))
    elif name == "sidebar":
        line((3, 4), (21, 4), (21, 20), (3, 20), (3, 4))
        line((15, 4), (15, 20))
    elif name == "fullscreen":
        for x, dx in ((4, 5), (20, -5)):
            for y, dy in ((4, 5), (20, -5)):
                line((x + dx, y), (x, y), (x, y + dy))
    elif name == "close":
        line((6, 6), (18, 18))
        line((18, 6), (6, 18))
    elif name == "minus":
        line((6, 12), (18, 12))
    elif name == "plus":
        line((6, 12), (18, 12))
        line((12, 6), (12, 18))
    else:
        raise ValueError("Unknown icon: {}".format(name))
    return pygame.transform.smoothscale(big, (size, size))


def step_buttons(
    screen: pygame.Surface,
    right: int,
    centre_y: int,
    style: Sequence[Color] = NEUTRAL,
    clip: Optional[pygame.Rect] = None,
) -> Tuple[pygame.Rect, pygame.Rect]:
    """The "-" and "+" buttons of a value, ending at ``right``."""
    size = px(22)
    plus = pygame.Rect(right - size, centre_y - size // 2, size, size)
    minus = plus.move(-(size + px(4)), 0)
    for rect, name in ((minus, "minus"), (plus, "plus")):
        box(screen, rect, style[1] if hovered(rect, clip) else style[0], 5)
        glyph = px(14)
        image = icon(name, glyph, TEXT_COLOR)
        screen.blit(image, image.get_rect(center=rect.center))
    return minus, plus
