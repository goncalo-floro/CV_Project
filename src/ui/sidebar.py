"""Sidebar with the furniture catalogue and the selected piece's actions.

Top part: one card per catalogue model (thumbnail, name and size). A card
is dragged into the room to place a new piece of that model. When the
cards do not fit, the list scrolls with the mouse wheel and a thin
scrollbar on the right shows where in the list you are.

Bottom part (only while a piece is selected): its name, its rotation
in degrees and the button to delete it.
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
SCROLLBAR_COLOR = (82, 94, 114)

CARD_HEIGHT = 56
CARD_GAP = 6
THUMBNAIL_SIZE = 46
_PADDING = 12
_LIST_TOP = 42  # where the card list starts, below the title
_SCROLLBAR_WIDTH = 4
_SELECTION_HEIGHT = 74  # height of the bottom part when a piece is selected


class Sidebar:
    """Draws the sidebar and remembers its clickable areas."""

    def __init__(self, models: Sequence[FurnitureModel]) -> None:
        self.models = list(models)
        self.title_font = pygame.font.Font(None, 24)
        self.body_font = pygame.font.Font(None, 19)
        self.small_font = pygame.font.Font(None, 16)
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
        """Scroll the card list (wheel up = positive ``steps`` = towards the top).

        The upper limit depends on the list height, so it is applied in draw().
        """
        self.scroll = max(0, self.scroll - steps * (CARD_HEIGHT + CARD_GAP))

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
            (rect.left + _PADDING, rect.top + 14),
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
            rect.top + _LIST_TOP,
            rect.width - 2 * _PADDING,
            max(0, bottom - rect.top - _LIST_TOP),
        )
        self._draw_cards(screen)

    def _draw_cards(self, screen: pygame.Surface) -> None:
        area = self._list_rect
        step = CARD_HEIGHT + CARD_GAP
        content_height = len(self.models) * step - CARD_GAP
        overflow = max(0, content_height - area.height)
        self.scroll = max(0, min(self.scroll, overflow))
        if not self.models:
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
        for index, model in enumerate(self.models):
            card = pygame.Rect(
                area.left, area.top + index * step - self.scroll, card_width, CARD_HEIGHT
            )
            if card.bottom < area.top or card.top > area.bottom:
                continue
            self._cards.append((card, model))
            hovered = card.collidepoint(mouse) and area.collidepoint(mouse)
            pygame.draw.rect(
                screen, CARD_HOVER_COLOR if hovered else CARD_COLOR, card, border_radius=6
            )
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
