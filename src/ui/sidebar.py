"""Sidebar with the furniture catalogue and the selected piece's actions.

Top part: one card per catalogue model (thumbnail, name and size). A card
is dragged into the room to place a new piece of that model. The list
scrolls with the mouse wheel when it does not fit.

Bottom part (only while a piece is selected): its name, position and
rotation, and the button to delete it (rotating is done with Q / E).
"""

from __future__ import annotations

from math import degrees
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pygame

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

CARD_HEIGHT = 76
THUMBNAIL_SIZE = 64
_PADDING = 14
_SELECTION_HEIGHT = 144  # height of the bottom part when a piece is selected


class Sidebar:
    """Draws the sidebar and remembers its clickable areas."""

    def __init__(self, models: Sequence[FurnitureModel]) -> None:
        self.models = list(models)
        self.title_font = pygame.font.Font(None, 28)
        self.body_font = pygame.font.Font(None, 22)
        self.small_font = pygame.font.Font(None, 19)
        self.scroll = 0  # pixels the card list is scrolled down
        self._thumbnails: Dict[str, pygame.Surface] = {
            model.id: render_thumbnail(model, THUMBNAIL_SIZE) for model in self.models
        }
        # Filled by draw(): where each card and button is on screen.
        self._cards: List[Tuple[pygame.Rect, FurnitureModel]] = []
        self._delete_rect: Optional[pygame.Rect] = None
        self._list_rect = pygame.Rect(0, 0, 0, 0)

    # --- Hit testing (uses the rectangles of the last draw) ---------------

    def model_at(self, pos: Tuple[int, int]) -> Optional[FurnitureModel]:
        """Catalogue model whose card is under ``pos``, if any."""
        if not self._list_rect.collidepoint(pos):
            return None
        return next((model for rect, model in self._cards if rect.collidepoint(pos)), None)

    def delete_button_at(self, pos: Tuple[int, int]) -> bool:
        """Whether ``pos`` is on the "Apagar" button (shown only with a selection)."""
        return self._delete_rect is not None and self._delete_rect.collidepoint(pos)

    def scroll_by(self, steps: int) -> None:
        """Scroll the card list (wheel up = positive ``steps`` = towards the top)."""
        self.scroll = max(0, self.scroll - steps * 40)  # clamped again in draw()

    # --- Drawing -----------------------------------------------------------

    def draw(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        selected: Optional[PlacedFurniture],
    ) -> None:
        pygame.draw.rect(screen, SIDEBAR_COLOR, rect, border_radius=12)
        screen.blit(
            self.title_font.render("Mobiliário", True, TEXT_COLOR),
            (rect.left + _PADDING, rect.top + 16),
        )
        screen.blit(
            self.small_font.render("Arrasta um objeto para a sala", True, SUBTITLE_COLOR),
            (rect.left + _PADDING, rect.top + 42),
        )

        bottom = rect.bottom - _PADDING
        self._delete_rect = None
        if selected is not None:
            bottom -= _SELECTION_HEIGHT
            self._draw_selection(
                screen,
                pygame.Rect(rect.left, bottom + _PADDING, rect.width, _SELECTION_HEIGHT),
                selected,
            )

        self._list_rect = pygame.Rect(
            rect.left + _PADDING,
            rect.top + 66,
            rect.width - 2 * _PADDING,
            max(0, bottom - rect.top - 66),
        )
        self._draw_cards(screen)

    def _draw_cards(self, screen: pygame.Surface) -> None:
        area = self._list_rect
        step = CARD_HEIGHT + 8
        content_height = len(self.models) * step - 8
        self.scroll = max(0, min(self.scroll, content_height - area.height))
        if not self.models:
            screen.blit(
                self.small_font.render("Sem modelos no catálogo.", True, SUBTITLE_COLOR),
                area.topleft,
            )

        mouse = pygame.mouse.get_pos()
        previous_clip = screen.get_clip()
        screen.set_clip(area)
        self._cards = []
        for index, model in enumerate(self.models):
            card = pygame.Rect(
                area.left, area.top + index * step - self.scroll, area.width, CARD_HEIGHT
            )
            if card.bottom < area.top or card.top > area.bottom:
                continue
            self._cards.append((card, model))
            hovered = card.collidepoint(mouse) and area.collidepoint(mouse)
            pygame.draw.rect(
                screen, CARD_HOVER_COLOR if hovered else CARD_COLOR, card, border_radius=8
            )
            thumbnail = self._thumbnails[model.id]
            screen.blit(thumbnail, (card.left + 6, card.centery - THUMBNAIL_SIZE // 2))
            text_left = card.left + THUMBNAIL_SIZE + 16
            text_width = card.right - text_left - 6
            screen.blit(
                self.body_font.render(_fit(self.body_font, model.name, text_width), True, TEXT_COLOR),
                (text_left, card.top + 18),
            )
            width, depth, height = model.size
            screen.blit(
                self.small_font.render(
                    "{:.2f} x {:.2f} x {:.2f} m".format(width, depth, height),
                    True,
                    SUBTITLE_COLOR,
                ),
                (text_left, card.top + 42),
            )
        screen.set_clip(previous_clip)

    def _draw_selection(
        self, screen: pygame.Surface, rect: pygame.Rect, selected: PlacedFurniture
    ) -> None:
        left = rect.left + _PADDING
        width = rect.width - 2 * _PADDING
        pygame.draw.line(screen, CARD_COLOR, (left, rect.top), (left + width, rect.top), 2)
        screen.blit(
            self.small_font.render("Selecionado", True, SELECTED_COLOR),
            (left, rect.top + 12),
        )
        screen.blit(
            self.body_font.render(_fit(self.body_font, selected.model.name, width), True, TEXT_COLOR),
            (left, rect.top + 32),
        )
        screen.blit(
            self.small_font.render(
                "x = {:.2f} m   y = {:.2f} m   {:.0f}°".format(
                    selected.x, selected.y, degrees(selected.rotation) % 360
                ),
                True,
                SUBTITLE_COLOR,
            ),
            (left, rect.top + 56),
        )

        screen.blit(
            self.small_font.render("Q / E: rodar 15°", True, SUBTITLE_COLOR),
            (left, rect.top + 76),
        )
        self._delete_rect = pygame.Rect(left, rect.top + 100, width, 34)
        self._button(
            screen, self._delete_rect, "Apagar (Delete)", DELETE_COLOR, DELETE_HOVER_COLOR
        )

    def _button(self, screen, rect, label, color, hover_color) -> None:
        hovered = rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(screen, hover_color if hovered else color, rect, border_radius=8)
        image = self.small_font.render(label, True, TEXT_COLOR)
        screen.blit(image, image.get_rect(center=rect.center))


def _fit(font: pygame.font.Font, text: str, width: int) -> str:
    """Shorten ``text`` with "..." until it fits in ``width`` pixels."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "...")[0] > width:
        text = text[:-1]
    return text + "..."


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
