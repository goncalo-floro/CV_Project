"""Main Pygame window layout and rendering.

Layout of the window, from top to bottom:

* header: title, name of the open file, "Abrir projeto" and "Sair" buttons;
* panel: one line with the room summary and, below it, the 3D room view;
* a line with the mouse / keyboard controls (inside the panel, at the bottom);
* optional boxes drawn over the bottom of the window: a red one with the
  last error and a yellow one with the import warnings.
"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pygame

from .camera import OrbitCamera
from .room_view import draw_room


# Works both as ``python src/main.py`` and as ``python -m src.main``.
if __package__ and __package__.startswith("src."):
    from ..room_input import RoomPlan
else:
    from room_input import RoomPlan


# Colours as (red, green, blue), 0-255.
BACKGROUND_COLOR = (24, 28, 36)
PANEL_COLOR = (33, 38, 48)
TEXT_COLOR = (232, 236, 242)
SUBTITLE_COLOR = (165, 176, 191)
BUTTON_COLOR = (56, 117, 219)
BUTTON_HOVER_COLOR = (75, 136, 238)
EXIT_COLOR = (150, 57, 62)
EXIT_HOVER_COLOR = (185, 71, 77)
ERROR_COLOR = (120, 45, 50)
WARNING_COLOR = (112, 84, 28)
# The window lists at most this many warnings; the console has them all.
MAX_WARNINGS_SHOWN = 4


class MainWindow:
    """Draws the whole window each frame and remembers clickable areas."""

    def __init__(self) -> None:
        # ``Font(None, size)`` uses Pygame's built-in default font.
        self.title_font = pygame.font.Font(None, 40)
        self.body_font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 19)
        self.error_font = pygame.font.Font(None, 21)
        # Clickable area of the warnings box, or None when it is not shown.
        self.warning_rect: Optional[pygame.Rect] = None

    def button_rects(self, screen_width: int) -> Tuple[pygame.Rect, pygame.Rect]:
        """Rectangles of the ``(open, exit)`` buttons, aligned to the right edge."""
        exit_rect = pygame.Rect(max(16, screen_width - 104), 20, 80, 44)
        open_rect = pygame.Rect(max(16, exit_rect.left - 172), 20, 160, 44)
        return open_rect, exit_rect

    def draw(
        self,
        screen: pygame.Surface,
        room: Optional[RoomPlan],
        current_path: Path,
        error_message: Optional[str],
        camera: OrbitCamera,
        button_rects: Tuple[pygame.Rect, pygame.Rect],
        show_warnings: bool = True,
    ) -> None:
        """Draw one full frame of the window.

        Args:
            screen: Surface of the window.
            room: Room to show, or ``None`` if no room is loaded.
            current_path: File whose name is shown under the title.
            error_message: Last error, shown in a red box (``None``: no box).
            camera: Camera used to draw the 3D view.
            button_rects: ``(open, exit)`` rectangles from :meth:`button_rects`.
            show_warnings: Whether to show the warnings box (if any).
        """
        # Header.
        screen.fill(BACKGROUND_COLOR)
        screen.blit(
            self.title_font.render("Interior Design Simulator", True, TEXT_COLOR),
            (28, 20),
        )
        screen.blit(
            self.body_font.render(current_path.name, True, SUBTITLE_COLOR),
            (30, 66),
        )
        self._draw_button(
            screen, button_rects[0], "Abrir projeto", BUTTON_COLOR, BUTTON_HOVER_COLOR
        )
        self._draw_button(
            screen, button_rects[1], "Sair", EXIT_COLOR, EXIT_HOVER_COLOR
        )

        # Panel that fills the rest of the window (``max(1, ...)`` keeps
        # the size valid when the window is tiny).
        panel = pygame.Rect(
            28,
            102,
            max(1, screen.get_width() - 56),
            max(1, screen.get_height() - 126),
        )
        pygame.draw.rect(screen, PANEL_COLOR, panel, border_radius=12)

        if room is not None:
            self._draw_room_summary(screen, panel, room, camera)
        else:
            message = self.body_font.render(
                "Abre um ficheiro DXF para visualizar a sala.", True, SUBTITLE_COLOR
            )
            screen.blit(message, message.get_rect(center=panel.center))

        controls = (
            "Botão esquerdo: mover a vista   |   Botão direito: orbitar"
            "   |   Roda: zoom   |   R: repor vista"
        )
        screen.blit(
            self.small_font.render(controls, True, SUBTITLE_COLOR),
            (panel.left + 20, panel.bottom - 26),
        )

        # Message boxes are stacked upwards from the bottom of the window:
        # the error box first, then the warnings box just above it.
        bottom = screen.get_height() - 12
        if error_message:
            bottom = self._draw_box(screen, [error_message], ERROR_COLOR, bottom).top - 8
        self.warning_rect = None
        if room is not None and room.warnings and show_warnings:
            self.warning_rect = self._draw_box(
                screen, _warning_lines(room.warnings), WARNING_COLOR, bottom
            )

    def _draw_button(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        label: str,
        color: Tuple[int, int, int],
        hover_color: Tuple[int, int, int],
    ) -> None:
        """Draw a rounded button, lighter while the mouse is over it."""
        button_color = (
            hover_color
            if rect.collidepoint(pygame.mouse.get_pos())
            else color
        )
        pygame.draw.rect(screen, button_color, rect, border_radius=8)
        label_image = self.body_font.render(label, True, TEXT_COLOR)
        screen.blit(label_image, label_image.get_rect(center=rect.center))

    def _draw_room_summary(
        self,
        screen: pygame.Surface,
        panel: pygame.Rect,
        room: RoomPlan,
        camera: OrbitCamera,
    ) -> None:
        """Draw the summary line (sizes, area, counts) and the 3D view below it."""
        min_x, min_y, max_x, max_y = room.bounds
        summary = (
            "Dimensões: {:.2f} x {:.2f} m   |   Área: {:.2f} m²"
            "   |   Pé-direito: {:.2f} m   |   Paredes: {:.2f} m"
            "   |   Portas: {}   |   Janelas: {}"
        ).format(
            max_x - min_x,
            max_y - min_y,
            room.area_m2,
            room.wall_height,
            room.wall_thickness,
            len(room.doors),
            len(room.windows),
        )
        screen.blit(
            self.body_font.render(summary, True, TEXT_COLOR),
            (panel.left + 20, panel.top + 16),
        )
        # Area of the panel left for the 3D view (between the summary line
        # and the controls line).
        room_area = pygame.Rect(
            panel.left + 20,
            panel.top + 54,
            max(0, panel.width - 40),
            max(0, panel.height - 92),
        )
        draw_room(screen, room, room_area, camera)

    def _draw_box(
        self,
        screen: pygame.Surface,
        paragraphs: Sequence[str],
        color: Tuple[int, int, int],
        bottom: int,
    ) -> pygame.Rect:
        """Draw word-wrapped paragraphs in a box whose bottom edge is ``bottom``.

        Paragraphs starting with ``-`` are list items: their continuation
        lines are indented. Returns the rectangle of the box.
        """
        # Word wrap: add words to the current line until it would become
        # wider than the box, then start a new line.
        max_width = max(80, screen.get_width() - 72)
        lines: List[str] = []
        for paragraph in paragraphs:
            current_line = ""
            for word in paragraph.split():
                candidate = "{} {}".format(current_line, word).strip()
                if current_line and self.error_font.size(candidate)[0] > max_width:
                    lines.append(current_line)
                    current_line = "  " + word if paragraph.startswith("-") else word
                else:
                    current_line = candidate
            if current_line:
                lines.append(current_line)

        # The box grows upwards from ``bottom`` to fit all the lines.
        line_height = self.error_font.get_linesize()
        box_height = line_height * len(lines) + 20
        box = pygame.Rect(
            24, bottom - box_height, screen.get_width() - 48, box_height
        )
        pygame.draw.rect(screen, color, box, border_radius=8)
        for index, line in enumerate(lines):
            rendered = self.error_font.render(line, True, TEXT_COLOR)
            screen.blit(
                rendered, (box.left + 12, box.top + 10 + index * line_height)
            )
        return box


def _warning_lines(warnings: Sequence[str]) -> List[str]:
    """Paragraphs for the warnings box: a header, the first few warnings
    as list items, and a note about how many more there are."""
    count = len(warnings)
    lines = [
        "{} aviso{} ao carregar; os elementos com problemas foram ignorados "
        "ou corrigidos e o resto da sala foi carregado. "
        "(Clica aqui para fechar.)".format(
            count, "" if count == 1 else "s"
        )
    ]
    lines += ["- " + warning for warning in warnings[:MAX_WARNINGS_SHOWN]]
    if count > MAX_WARNINGS_SHOWN:
        lines.append(
            "... e mais {} (lista completa na consola).".format(
                count - MAX_WARNINGS_SHOWN
            )
        )
    return lines
