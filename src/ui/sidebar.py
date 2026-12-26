"""Sidebar with the furniture catalogue and the selected piece's actions.

Top part: one card per catalogue model (thumbnail, name and size). A card
is dragged into the room to place a new piece of that model. When the
cards do not fit, the list scrolls with the mouse wheel and a thin
scrollbar on the right shows where in the list you are.

Below the furniture, the "Luminárias" cards (``models/luminaires.json``),
dragged into the room the same way to place a light.

Bottom part (only while something is selected): for a piece, its name,
its rotation in degrees and the button to delete it; for a light, its
name, how it is mounted, its on / off switch, and +/- buttons for its flux (lm), colour
temperature (K) and height, then the delete button. At the very bottom, when
the room has lights, a button switches them all (also in first person, see
``pipeline_panel``).
"""

from __future__ import annotations

from math import cos, degrees, pi, sin
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pygame

if __package__ and __package__.startswith("src."):
    from ..scene.luminaires import (
        CEILING,
        FLUX,
        HEIGHT,
        KELVIN,
        SPOT,
        LightPreset,
        PlacedLight,
        light_color,
    )
else:
    from scene.luminaires import (
        CEILING,
        FLUX,
        HEIGHT,
        KELVIN,
        SPOT,
        LightPreset,
        PlacedLight,
        light_color,
    )

if TYPE_CHECKING:
    from src.scene.catalog import FurnitureModel
    from src.scene.furniture import PlacedFurniture


SIDEBAR_COLOR = (33, 38, 48)
CARD_COLOR = (44, 51, 64)
CARD_HOVER_COLOR = (56, 65, 82)
THUMBNAIL_BACKGROUND = (62, 72, 90)
TEXT_COLOR = (232, 236, 242)
SUBTITLE_COLOR = (165, 176, 191)
DELETE_COLOR = (150, 57, 62)
DELETE_HOVER_COLOR = (185, 71, 77)
SELECTED_COLOR = (238, 190, 92)
SCROLLBAR_COLOR = (82, 94, 114)
ON_COLOR = (90, 200, 120)
OFF_COLOR = (82, 94, 114)

CARD_HEIGHT = 56
CARD_GAP = 6
THUMBNAIL_SIZE = 46
_PADDING = 12
_LIST_TOP = 42  # where the card list starts, below the title
_SCROLLBAR_WIDTH = 4
_SELECTION_HEIGHT = 74  # height of the bottom part when a piece is selected
_HEADER_HEIGHT = 26  # the "Luminárias" title inside the list
_ADJUST_ROW = 26  # one "Fluxo  800 lm  [-] [+]" row of a selected light
_SWITCH_SIZE = (30, 16)
ALL_LIGHTS_HEIGHT = 46  # the "Desligar todas as luzes" button and its gap
_NOTE_HEIGHT = 16  # the warning line under a selected light's name
NOTE_COLOR = (238, 190, 92)
_MOUNT_NAMES = {"ceiling": "teto", "floor": "chão", "furniture": "em móvel"}


class Sidebar:
    """Draws the sidebar and remembers its clickable areas."""

    def __init__(
        self, models: Sequence[FurnitureModel], presets: Sequence[LightPreset] = ()
    ) -> None:
        self.models = list(models)
        self.presets = list(presets)
        self.title_font = pygame.font.Font(None, 24)
        self.body_font = pygame.font.Font(None, 19)
        self.small_font = pygame.font.Font(None, 16)
        self.scroll = 0  # pixels the card list is scrolled down
        self._thumbnails: Dict[str, pygame.Surface] = {
            model.id: render_thumbnail(model, THUMBNAIL_SIZE) for model in self.models
        }
        self._icons: Dict[str, pygame.Surface] = {
            preset.id: render_light_icon(preset, THUMBNAIL_SIZE) for preset in self.presets
        }
        # Filled by draw(): where each card and button is on screen.
        self._cards: List[Tuple[pygame.Rect, Union[FurnitureModel, LightPreset]]] = []
        self._delete_rect: Optional[pygame.Rect] = None
        self._adjust_rects: List[Tuple[pygame.Rect, Tuple[str, int]]] = []
        self._switch_rect: Optional[pygame.Rect] = None
        self._all_lights_rect: Optional[pygame.Rect] = None
        self._list_rect = pygame.Rect(0, 0, 0, 0)

    # --- Hit testing (uses the rectangles of the last draw) ---------------

    def model_at(self, pos: Tuple[int, int]) -> Optional[FurnitureModel]:
        """Catalogue model whose card is under ``pos``, if any."""
        entry = self._card_at(pos)
        return None if isinstance(entry, LightPreset) else entry

    def preset_at(self, pos: Tuple[int, int]) -> Optional[LightPreset]:
        """Light card under ``pos``, if any."""
        entry = self._card_at(pos)
        return entry if isinstance(entry, LightPreset) else None

    def adjust_button_at(self, pos: Tuple[int, int]) -> Optional[Tuple[str, int]]:
        """The +/- button of a selected light under ``pos``: (what, steps)."""
        return next(
            (action for rect, action in self._adjust_rects if rect.collidepoint(pos)), None
        )

    def switch_at(self, pos: Tuple[int, int]) -> bool:
        """Whether ``pos`` is on the selected light's on / off row."""
        return self._switch_rect is not None and self._switch_rect.collidepoint(pos)

    def all_lights_button_at(self, pos: Tuple[int, int]) -> bool:
        """Whether ``pos`` is on the button that switches every light."""
        return self._all_lights_rect is not None and self._all_lights_rect.collidepoint(pos)

    def _card_at(self, pos: Tuple[int, int]):
        if not self._list_rect.collidepoint(pos):
            return None
        return next((entry for rect, entry in self._cards if rect.collidepoint(pos)), None)

    def delete_button_at(self, pos: Tuple[int, int]) -> bool:
        """Whether ``pos`` is on the "Apagar" button (shown only with a selection)."""
        return self._delete_rect is not None and self._delete_rect.collidepoint(pos)

    def scroll_by(self, steps: int) -> None:
        """Scroll the card list (wheel up = positive ``steps`` = towards the top).

        The upper limit depends on the list height, so it is applied in draw().
        """
        self.scroll = max(0, self.scroll - steps * (CARD_HEIGHT + CARD_GAP))

    # --- Drawing -----------------------------------------------------------

    def draw(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        selected: Optional[Union[PlacedFurniture, PlacedLight]],
        note: Optional[str] = None,
        lights: Sequence[PlacedLight] = (),
    ) -> None:
        """``note``: a warning shown under a selected light's name;
        ``lights``: the room's lights, for the button that switches them all."""
        pygame.draw.rect(screen, SIDEBAR_COLOR, rect, border_radius=12)
        screen.blit(
            self.title_font.render("Mobiliário", True, TEXT_COLOR),
            (rect.left + _PADDING, rect.top + 14),
        )

        bottom = rect.bottom - _PADDING
        self._delete_rect = None
        self._adjust_rects = []
        self._switch_rect = None
        self._all_lights_rect = draw_all_lights_button(screen, rect, self.body_font, lights)
        if self._all_lights_rect is not None:
            bottom -= ALL_LIGHTS_HEIGHT
        if selected is not None:
            height = _selection_height(selected) + (_NOTE_HEIGHT if note else 0)
            bottom -= height
            area = pygame.Rect(rect.left, bottom + _PADDING, rect.width, height)
            if isinstance(selected, PlacedLight):
                self._draw_light_selection(screen, area, selected, note)
            else:
                self._draw_selection(screen, area, selected)

        self._list_rect = pygame.Rect(
            rect.left + _PADDING,
            rect.top + _LIST_TOP,
            rect.width - 2 * _PADDING,
            max(0, bottom - rect.top - _LIST_TOP),
        )
        self._draw_cards(screen)

    def _draw_cards(self, screen: pygame.Surface) -> None:
        area = self._list_rect
        step = CARD_HEIGHT + CARD_GAP
        # Furniture cards, then the "Luminárias" title and the light cards:
        # (offset from the top of the list, entry).
        entries: List[Tuple[int, object]] = [
            (index * step, model) for index, model in enumerate(self.models)
        ]
        top = len(self.models) * step
        if self.presets:
            entries.append((top, "Luminárias"))
            top += _HEADER_HEIGHT
            entries += [(top + index * step, preset) for index, preset in enumerate(self.presets)]
            top += len(self.presets) * step
        content_height = max(0, top - CARD_GAP)
        overflow = max(0, content_height - area.height)
        self.scroll = max(0, min(self.scroll, overflow))
        if not self.models and not self.presets:
            screen.blit(
                self.small_font.render("Catálogo vazio.", True, SUBTITLE_COLOR),
                area.topleft,
            )

        # Leave room for the scrollbar when the list does not fit.
        card_width = area.width - (_SCROLLBAR_WIDTH + 4 if overflow else 0)
        mouse = pygame.mouse.get_pos()
        previous_clip = screen.get_clip()
        screen.set_clip(area)
        self._cards = []
        for offset, model in entries:
            if isinstance(model, str):  # the "Luminárias" title
                screen.blit(
                    self.title_font.render(model, True, TEXT_COLOR),
                    (area.left, area.top + offset - self.scroll + 6),
                )
                continue
            card = pygame.Rect(
                area.left, area.top + offset - self.scroll, card_width, CARD_HEIGHT
            )
            if card.bottom < area.top or card.top > area.bottom:
                continue
            self._cards.append((card, model))
            hovered = card.collidepoint(mouse) and area.collidepoint(mouse)
            pygame.draw.rect(
                screen, CARD_HOVER_COLOR if hovered else CARD_COLOR, card, border_radius=6
            )
            if isinstance(model, LightPreset):
                self._draw_light_card(screen, card, model)
                continue
            thumbnail = self._thumbnails[model.id]
            screen.blit(thumbnail, (card.left + 5, card.centery - THUMBNAIL_SIZE // 2))
            text_left = card.left + THUMBNAIL_SIZE + 12
            text_width = card.right - text_left - 6
            screen.blit(
                self.body_font.render(
                    _fit(self.body_font, model.name, text_width), True, TEXT_COLOR
                ),
                (text_left, card.top + 13),
            )
            width, depth, height = model.size
            screen.blit(
                self.small_font.render(
                    "{:.2f} x {:.2f} x {:.2f} m".format(width, depth, height),
                    True,
                    SUBTITLE_COLOR,
                ),
                (text_left, card.top + 32),
            )
        screen.set_clip(previous_clip)

        if overflow:
            # Thumb size = visible fraction of the list; position = how far
            # down it is scrolled.
            thumb_height = max(24, area.height * area.height // content_height)
            thumb_top = area.top + (area.height - thumb_height) * self.scroll // overflow
            pygame.draw.rect(
                screen,
                SCROLLBAR_COLOR,
                pygame.Rect(
                    area.right - _SCROLLBAR_WIDTH, thumb_top, _SCROLLBAR_WIDTH, thumb_height
                ),
                border_radius=2,
            )

    def _draw_light_card(
        self, screen: pygame.Surface, card: pygame.Rect, preset: LightPreset
    ) -> None:
        screen.blit(self._icons[preset.id], (card.left + 5, card.centery - THUMBNAIL_SIZE // 2))
        text_left = card.left + THUMBNAIL_SIZE + 12
        text_width = card.right - text_left - 6
        screen.blit(
            self.body_font.render(_fit(self.body_font, preset.name, text_width), True, TEXT_COLOR),
            (text_left, card.top + 13),
        )
        details = "{:.0f} lm  {:.0f} K  {}".format(
            preset.flux_lm, preset.kelvin, _MOUNT_NAMES[preset.mount]
        )
        screen.blit(
            self.small_font.render(
                _fit(self.small_font, details, text_width), True, SUBTITLE_COLOR
            ),
            (text_left, card.top + 32),
        )

    def _draw_light_selection(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        light: PlacedLight,
        note: Optional[str] = None,
    ) -> None:
        """Name and mount, one row per value with -/+ buttons, then "Apagar"."""
        left = rect.left + _PADDING
        width = rect.width - 2 * _PADDING
        pygame.draw.line(screen, CARD_COLOR, (left, rect.top), (left + width, rect.top), 2)
        mount = self.small_font.render(_MOUNT_NAMES[light.mount], True, SUBTITLE_COLOR)
        screen.blit(mount, (left + width - mount.get_width(), rect.top + 12))
        screen.blit(
            self.body_font.render(
                _fit(self.body_font, light.preset.name, width - mount.get_width() - 8),
                True,
                SELECTED_COLOR,
            ),
            (left, rect.top + 10),
        )
        top = rect.top + 34
        if note:
            screen.blit(
                self.small_font.render(_fit(self.small_font, note, width), True, NOTE_COLOR),
                (left, top - 2),
            )
            top += _NOTE_HEIGHT
        # The switch, right above the lumens; the whole row can be clicked.
        row = pygame.Rect(left, top, width, 22)
        self._switch_rect = row
        screen.blit(self.small_font.render("Luz", True, SUBTITLE_COLOR), (left, top + 6))
        state = self.body_font.render("Ligada" if light.on else "Desligada", True, TEXT_COLOR)
        screen.blit(state, (left + width - 60 - state.get_width(), top + 4))
        draw_switch(screen, row.right, row.centery, light.on)
        top += _ADJUST_ROW
        for label, value, what in _light_rows(light):
            screen.blit(self.small_font.render(label, True, SUBTITLE_COLOR), (left, top + 6))
            minus = pygame.Rect(left + width - 52, top, 24, 22)
            plus = pygame.Rect(left + width - 24, top, 24, 22)
            text = self.body_font.render(value, True, TEXT_COLOR)
            screen.blit(text, (minus.left - 8 - text.get_width(), top + 4))
            self._button(screen, minus, "-", CARD_COLOR, CARD_HOVER_COLOR)
            self._button(screen, plus, "+", CARD_COLOR, CARD_HOVER_COLOR)
            self._adjust_rects += [(minus, (what, -1)), (plus, (what, 1))]
            top += _ADJUST_ROW
        self._delete_rect = pygame.Rect(left, top + 4, width, 30)
        self._button(screen, self._delete_rect, "Apagar", DELETE_COLOR, DELETE_HOVER_COLOR)

    def _draw_selection(
        self, screen: pygame.Surface, rect: pygame.Rect, selected: PlacedFurniture
    ) -> None:
        left = rect.left + _PADDING
        width = rect.width - 2 * _PADDING
        pygame.draw.line(screen, CARD_COLOR, (left, rect.top), (left + width, rect.top), 2)
        # Rotation on the right, the name in the space left of it.
        angle = self.body_font.render(
            "{:.0f}°".format(degrees(selected.rotation) % 360), True, SUBTITLE_COLOR
        )
        screen.blit(angle, (left + width - angle.get_width(), rect.top + 10))
        name_width = width - angle.get_width() - 8
        screen.blit(
            self.body_font.render(
                _fit(self.body_font, selected.model.name, name_width), True, SELECTED_COLOR
            ),
            (left, rect.top + 10),
        )
        self._delete_rect = pygame.Rect(left, rect.top + 32, width, 30)
        self._button(screen, self._delete_rect, "Apagar", DELETE_COLOR, DELETE_HOVER_COLOR)

    def _button(self, screen, rect, label, color, hover_color) -> None:
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(screen, hover_color if hovered else color, rect, border_radius=6)
        image = self.body_font.render(label, True, TEXT_COLOR)
        screen.blit(image, image.get_rect(center=rect.center))


def _fit(font: pygame.font.Font, text: str, width: int) -> str:
    """Shorten ``text`` with "..." until it fits in ``width`` pixels."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "...")[0] > width:
        text = text[:-1]
    return text + "..."


def draw_switch(screen: pygame.Surface, right: int, centre_y: int, on: bool) -> None:
    """Small on / off switch ending at ``right`` (knob right = on)."""
    width, height = _SWITCH_SIZE
    track = pygame.Rect(right - width, centre_y - height // 2, width, height)
    pygame.draw.rect(screen, ON_COLOR if on else OFF_COLOR, track, border_radius=height // 2)
    radius = height // 2 - 2
    knob_x = track.right - radius - 3 if on else track.left + radius + 3
    pygame.draw.circle(screen, TEXT_COLOR, (knob_x, track.centery), radius)


def draw_all_lights_button(
    screen: pygame.Surface,
    panel: pygame.Rect,
    font: pygame.font.Font,
    lights: Sequence[PlacedLight],
) -> Optional[pygame.Rect]:
    """The button at the bottom of ``panel`` that switches every light;
    returns where it is (``None``: the room has no lights)."""
    if not lights:
        return None
    rect = pygame.Rect(
        panel.left + _PADDING, panel.bottom - _PADDING - 30, panel.width - 2 * _PADDING, 30
    )
    hovered = pygame.mouse.get_visible() and rect.collidepoint(pygame.mouse.get_pos())
    pygame.draw.rect(screen, CARD_HOVER_COLOR if hovered else CARD_COLOR, rect, border_radius=6)
    any_on = any(light.on for light in lights)
    text = "Desligar todas as luzes" if any_on else "Ligar todas as luzes"
    label = font.render(text, True, TEXT_COLOR)
    screen.blit(label, label.get_rect(center=rect.center))
    return rect


def _light_rows(light: PlacedLight) -> List[Tuple[str, str, str]]:
    """(label, value, what to adjust) of each editable value of a light."""
    rows = [
        ("Fluxo", "{:.0f} lm".format(light.flux_lm), FLUX),
        ("Cor", "{:.0f} K".format(light.kelvin), KELVIN),
    ]
    if light.mount != CEILING:
        rows.append(("Altura", "{:.1f} m".format(light.height_m), HEIGHT))
    return rows


def _selection_height(selected) -> int:
    """Height of the bottom part for ``selected`` (a piece or a light)."""
    if isinstance(selected, PlacedLight):
        return 34 + (1 + len(_light_rows(selected))) * _ADJUST_ROW + 38
    return _SELECTION_HEIGHT


def render_light_icon(preset: LightPreset, size: int) -> pygame.Surface:
    """Small picture of a light card: a bulb in the light's colour, a cone
    for a spot or rays for a point light, and the ceiling or the floor."""
    surface = pygame.Surface((size, size))
    surface.fill(THUMBNAIL_BACKGROUND)
    color = tuple(int(round(255 * c ** (1 / 2.2))) for c in light_color(preset.kelvin))
    line = (150, 160, 178)
    cx = size // 2
    if preset.mount == CEILING:
        pygame.draw.line(surface, line, (4, 6), (size - 5, 6), 2)
        bulb = (cx, 11)
    else:
        pygame.draw.line(surface, line, (6, size - 6), (size - 7, size - 6), 2)
        pygame.draw.line(surface, line, (cx, size - 6), (cx, size // 2), 2)
        bulb = (cx, size // 2 - 4)
    if preset.kind == SPOT:
        spread = 16
        pygame.draw.polygon(
            surface,
            tuple(c // 2 + 20 for c in color),
            [bulb, (bulb[0] - spread, size - 8), (bulb[0] + spread, size - 8)],
        )
    else:
        for index in range(8):
            angle = index * pi / 4
            start = (bulb[0] + 7 * cos(angle), bulb[1] + 7 * sin(angle))
            end = (bulb[0] + 12 * cos(angle), bulb[1] + 12 * sin(angle))
            pygame.draw.line(surface, color, start, end, 2)
    pygame.draw.circle(surface, color, bulb, 5)
    return surface


def render_thumbnail(model: FurnitureModel, size: int) -> pygame.Surface:
    """Small picture of a model, seen diagonally from above.

    Same method as the room view, on a fixed orthographic camera: rotate
    the model 45 degrees around Z, tilt it 30 degrees towards the viewer,
    scale it to fit, and draw its triangles from the farthest to the nearest.
    """
    surface = pygame.Surface((size, size))
    surface.fill(THUMBNAIL_BACKGROUND)
    yaw, pitch = np.radians(-35), np.radians(30)
    cz, sz = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)
    around_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    # Camera space: x right, y up on screen, z towards the viewer.
    tilt = np.array([[1, 0, 0], [0, sx, cx], [0, -cx, sx]])
    points = model.vertices @ (tilt @ around_z).T

    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    scale = (size - 10) / max(high - low)
    center = (low + high) / 2
    screen_x = size / 2 + (points[:, 0] - center[0]) * scale
    screen_y = size / 2 - (points[:, 1] - center[1]) * scale

    faces = model.faces
    corners = model.vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths < 1e-12] = 1.0
    light = np.array([-0.45, -0.55, 0.7]) / np.linalg.norm([-0.45, -0.55, 0.7])
    brightness = 0.48 + 0.52 * np.abs(normals @ light) / lengths
    colors = np.clip(model.face_colors * brightness[:, None], 0, 255).astype(int)

    depth = points[faces, 2].mean(axis=1)
    for index in np.argsort(depth):  # smallest z = farthest from the viewer
        triangle = list(zip(screen_x[faces[index]], screen_y[faces[index]]))
        color = tuple(colors[index])
        if model.face_alpha[index] < 255:
            # Glass: mix with the background instead of covering it.
            a = model.face_alpha[index] / 255
            color = tuple(int(c * a + b * (1 - a)) for c, b in zip(color, THUMBNAIL_BACKGROUND))
        pygame.draw.polygon(surface, color, triangle)
    return surface
