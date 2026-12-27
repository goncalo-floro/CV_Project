"""Sidebar with the furniture catalogue and the selected piece's actions.

Top part: one card per catalogue model (thumbnail, name and size). A card
is dragged into the room to place a new piece of that model. When the
cards do not fit, the list scrolls with the mouse wheel and a thin
scrollbar on the right shows where in the list you are.

Below the furniture, the "Luminárias" cards (``models/luminaires.json``),
dragged into the room the same way to place a light.

Bottom part (only while something is selected): for a piece, its name,
its rotation in degrees and the button to delete it; for a light, its
name, how it is mounted, its on / off switch, and +/- buttons for its flux
(lm), colour temperature (K) and height, then the delete button. At the very
bottom, when the room has lights, a button switches them all (also in first
person, see ``pipeline_panel``).
"""

from __future__ import annotations

from math import cos, degrees, pi, sin
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pygame

from . import theme
from .theme import px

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


THUMBNAIL_SIZE = 46  # before scaling, like every size passed to ``px``
_THUMBNAIL_PIXELS = 184  # pictures are drawn once this large, then reduced
_ROW_STEP = 28  # one "Fluxo  800 lm  [-] [+]" row of a selected light
_MOUNT_NAMES = {"ceiling": "teto", "floor": "chão", "furniture": "em móvel"}


class Sidebar:
    """Draws the sidebar and remembers its clickable areas."""

    def __init__(
        self, models: Sequence[FurnitureModel], presets: Sequence[LightPreset] = ()
    ) -> None:
        self.models = list(models)
        self.presets = list(presets)
        self.scroll = 0  # pixels the card list is scrolled down
        # Card pictures at full size, and reduced to the current scale.
        self._pictures: Dict[object, pygame.Surface] = {}
        for model in self.models:
            self._pictures[id(model)] = render_thumbnail(model, _THUMBNAIL_PIXELS)
        for preset in self.presets:
            self._pictures[id(preset)] = render_light_icon(preset, _THUMBNAIL_PIXELS)
        self._reduced: Dict[object, pygame.Surface] = {}
        # Filled by draw(): where each card and button is on screen.
        self._cards: List[Tuple[pygame.Rect, Union[FurnitureModel, LightPreset]]] = []
        self._delete_rect: Optional[pygame.Rect] = None
        self._adjust_rects: List[Tuple[pygame.Rect, Tuple[str, int]]] = []
        self._switch_rect: Optional[pygame.Rect] = None
        self._all_lights_rect: Optional[pygame.Rect] = None
        self._list_rect = pygame.Rect(0, 0, 0, 0)

    def hide(self) -> None:
        """Forget the clickable areas (the sidebar is not on screen)."""
        self._cards = []
        self._adjust_rects = []
        self._delete_rect = self._switch_rect = self._all_lights_rect = None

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
        self.scroll = max(0, self.scroll - steps * px(62))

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
        self.hide()
        theme.box(screen, rect, theme.SURFACE_COLOR, 12)
        padding = px(12)
        theme.text(
            screen, "Mobiliário", "heading", theme.TEXT_COLOR,
            midleft=(rect.left + padding, rect.top + px(22)),
        )

        # From the bottom up: the button of all the lights, the selection
        # and, in the space that is left, the list of cards.
        bottom = rect.bottom - padding
        self._all_lights_rect = draw_all_lights_button(screen, rect, lights)
        if self._all_lights_rect is not None:
            bottom = self._all_lights_rect.top - px(8)
        if selected is not None:
            height = self._selection_height(selected, note)
            box = pygame.Rect(
                rect.left + px(8), bottom - height, rect.width - 2 * px(8), height
            )
            self._draw_selection(screen, box, selected, note)
            bottom = box.top - px(8)

        top = rect.top + px(42)
        self._list_rect = pygame.Rect(
            rect.left + padding, top, rect.width - 2 * padding, max(0, bottom - top)
        )
        self._draw_cards(screen)

    def _draw_cards(self, screen: pygame.Surface) -> None:
        area = self._list_rect
        card_height, gap = px(56), px(6)
        step = card_height + gap
        # Furniture cards, then the "Luminárias" title and the light cards:
        # (offset from the top of the list, entry).
        entries: List[Tuple[int, object]] = [
            (index * step, model) for index, model in enumerate(self.models)
        ]
        top = len(self.models) * step
        if self.presets:
            entries.append((top, "Luminárias"))
            top += px(32)
            entries += [(top + index * step, preset) for index, preset in enumerate(self.presets)]
            top += len(self.presets) * step
        content_height = max(0, top - gap)
        overflow = max(0, content_height - area.height)
        self.scroll = max(0, min(self.scroll, overflow))

        # Leave room for the scrollbar when the list does not fit.
        card_width = area.width - (px(8) if overflow else 0)
        previous_clip = screen.get_clip()
        screen.set_clip(area.clip(previous_clip))
        if not entries:
            theme.text(
                screen, "Catálogo vazio.", "small", theme.MUTED_COLOR, topleft=area.topleft
            )
        for offset, entry in entries:
            card = pygame.Rect(
                area.left, area.top + offset - self.scroll, card_width, card_height
            )
            if card.bottom < area.top or card.top > area.bottom:
                continue
            if isinstance(entry, str):  # the "Luminárias" title
                theme.text(
                    screen, entry, "heading", theme.TEXT_COLOR,
                    midleft=(card.left, card.top + px(16)),
                )
                continue
            self._cards.append((card, entry))
            self._draw_card(screen, card, entry)
        screen.set_clip(previous_clip)
        theme.scrollbar(screen, area, content_height, self.scroll)

    def _draw_card(
        self,
        screen: pygame.Surface,
        card: pygame.Rect,
        entry: Union[FurnitureModel, LightPreset],
    ) -> None:
        """Picture, name and size (or, for a light, flux, colour and mount)."""
        over = theme.hovered(card, self._list_rect)
        theme.box(screen, card, theme.CARD_HOVER_COLOR if over else theme.CARD_COLOR, 8)
        if isinstance(entry, LightPreset):
            details = "{:.0f} lm · {:.0f} K · {}".format(
                entry.flux_lm, entry.kelvin, _MOUNT_NAMES[entry.mount]
            )
        else:
            details = "{:.2f} × {:.2f} × {:.2f} m".format(*entry.size)
        size = px(THUMBNAIL_SIZE)
        tile = pygame.Rect(card.left + px(5), card.centery - size // 2, size, size)
        theme.box(screen, tile, theme.TILE_COLOR, 6)
        screen.blit(self._picture(entry, size), tile)
        left = tile.right + px(9)
        width = card.right - left - px(6)
        theme.text(
            screen, theme.fit(entry.name, "body", width), "body", theme.TEXT_COLOR,
            midleft=(left, card.top + px(19)),
        )
        theme.text(
            screen, theme.fit(details, "small", width), "small", theme.MUTED_COLOR,
            midleft=(left, card.top + px(38)),
        )

    def _picture(self, entry: object, size: int) -> pygame.Surface:
        """The entry's picture, ``size`` pixels wide."""
        picture = self._reduced.get(id(entry))
        if picture is None or picture.get_width() != size:
            picture = pygame.transform.smoothscale(self._pictures[id(entry)], (size, size))
            self._reduced[id(entry)] = picture
        return picture

    def _selection_height(
        self, selected: Union[PlacedFurniture, PlacedLight], note: Optional[str]
    ) -> int:
        """Height of the box drawn by :meth:`_draw_selection`."""
        rows = 0
        if isinstance(selected, PlacedLight):
            rows = 1 + len(_light_rows(selected))
        return px(36) + (px(18) if note else 0) + rows * px(_ROW_STEP) + px(4 + 30 + 8)

    def _draw_selection(
        self,
        screen: pygame.Surface,
        box: pygame.Rect,
        selected: Union[PlacedFurniture, PlacedLight],
        note: Optional[str],
    ) -> None:
        """Name (and rotation or mount), a light's values, then "Apagar"."""
        theme.box(screen, box, theme.CARD_COLOR, 8)
        style = (theme.CARD_HOVER_COLOR, theme.OFF_COLOR)
        left, right = box.left + px(8), box.right - px(8)
        if isinstance(selected, PlacedLight):
            name, detail = selected.preset.name, _MOUNT_NAMES[selected.mount]
        else:
            name = selected.model.name
            detail = "{:.0f}°".format(degrees(selected.rotation) % 360)
        centre_y = box.top + px(18)
        shown = theme.text(
            screen, detail, "small", theme.MUTED_COLOR, midright=(right, centre_y)
        )
        theme.text(
            screen, theme.fit(name, "strong", shown.left - left - px(8)), "strong",
            theme.HIGHLIGHT_COLOR, midleft=(left, centre_y),
        )
        top = box.top + px(36)
        if note:
            theme.text(
                screen, theme.fit(note, "small", right - left), "small",
                theme.HIGHLIGHT_COLOR, midleft=(left, top + px(4)),
            )
            top += px(18)
        if isinstance(selected, PlacedLight):
            # The switch, right above the lumens; the whole row can be clicked.
            row = pygame.Rect(left, top, right - left, px(_ROW_STEP))
            self._switch_rect = row
            theme.hovered(row)
            theme.text(
                screen, "Ligada" if selected.on else "Desligada", "body",
                theme.TEXT_COLOR, midleft=(left, row.centery),
            )
            theme.switch(screen, right, row.centery, selected.on)
            top = row.bottom
            for label, value, what in _light_rows(selected):
                centre_y = top + px(_ROW_STEP) // 2
                minus, plus = theme.step_buttons(screen, right, centre_y, style)
                self._adjust_rects += [(minus, (what, -1)), (plus, (what, 1))]
                theme.text(
                    screen, label, "small", theme.MUTED_COLOR, midleft=(left, centre_y)
                )
                theme.text(
                    screen, value, "body", theme.TEXT_COLOR,
                    midright=(minus.left - px(8), centre_y),
                )
                top += px(_ROW_STEP)
        self._delete_rect = pygame.Rect(left, top + px(4), right - left, px(30))
        theme.button(screen, self._delete_rect, "Apagar", theme.DANGER)


def draw_all_lights_button(
    screen: pygame.Surface, panel: pygame.Rect, lights: Sequence[PlacedLight]
) -> Optional[pygame.Rect]:
    """The button at the bottom of ``panel`` that switches every light;
    returns where it is (``None``: the room has no lights)."""
    if not lights:
        return None
    margin, height = px(8), px(32)
    rect = pygame.Rect(
        panel.left + margin, panel.bottom - margin - height, panel.width - 2 * margin, height
    )
    any_on = any(light.on for light in lights)
    theme.button(screen, rect, "Desligar todas as luzes" if any_on else "Ligar todas as luzes")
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


def render_light_icon(preset: LightPreset, size: int) -> pygame.Surface:
    """Small picture of a light card: a bulb in the light's colour, a cone
    for a spot or rays for a point light, and the ceiling or the floor."""
    surface = _empty_picture(size)
    color = tuple(int(round(255 * c ** (1 / 2.2))) for c in light_color(preset.kelvin))
    line = (150, 160, 178)
    unit = size / 46  # the picture is described on a 46 x 46 grid
    width = max(1, round(2 * unit))

    def at(x: float, y: float) -> Tuple[float, float]:
        return x * unit, y * unit

    if preset.mount == CEILING:
        pygame.draw.line(surface, line, at(6, 7), at(40, 7), width)
        bulb = (23, 12)
    else:
        pygame.draw.line(surface, line, at(8, 39), at(38, 39), width)
        pygame.draw.line(surface, line, at(23, 39), at(23, 23), width)
        bulb = (23, 19)
    if preset.kind == SPOT:
        pygame.draw.polygon(
            surface,
            tuple(c // 2 + 20 for c in color),
            [at(*bulb), at(bulb[0] - 15, 38), at(bulb[0] + 15, 38)],
        )
    else:
        for index in range(8):
            x, y = cos(index * pi / 4), sin(index * pi / 4)
            if preset.mount == CEILING and y < -0.1:
                continue  # these rays would cross the ceiling
            pygame.draw.line(
                surface,
                color,
                at(bulb[0] + 8 * x, bulb[1] + 8 * y),
                at(bulb[0] + 13 * x, bulb[1] + 13 * y),
                width,
            )
    pygame.draw.circle(surface, color, at(*bulb), 5 * unit)
    return surface


def _empty_picture(size: int) -> pygame.Surface:
    """Transparent, but already the tile's colour so that reducing the
    picture gives clean edges."""
    surface = pygame.Surface((size, size), pygame.SRCALPHA)
    surface.fill((*theme.TILE_COLOR, 0))
    return surface


def render_thumbnail(model: FurnitureModel, size: int) -> pygame.Surface:
    """Small picture of a model, seen diagonally from above.

    Same method as the room view, on a fixed orthographic camera: rotate
    the model 45 degrees around Z, tilt it 30 degrees towards the viewer,
    scale it to fit, and draw its triangles from the farthest to the nearest.
    """
    surface = _empty_picture(size)
    yaw, pitch = np.radians(-35), np.radians(30)
    cz, sz = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)
    around_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    # Camera space: x right, y up on screen, z towards the viewer.
    tilt = np.array([[1, 0, 0], [0, sx, cx], [0, -cx, sx]])
    points = model.vertices @ (tilt @ around_z).T

    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    scale = size * 0.8 / max(high - low)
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
            color = tuple(int(c * a + b * (1 - a)) for c, b in zip(color, theme.TILE_COLOR))
        pygame.draw.polygon(surface, color, triangle)
    return surface
