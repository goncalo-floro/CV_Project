"""Main Pygame window layout and rendering."""

from pathlib import Path
from typing import Optional, Tuple

import pygame

from .camera import OrbitCamera
from .room_view import draw_room


if __package__ and __package__.startswith("src."):
    from ..room_input import RoomPlan
else:
    from room_input import RoomPlan


BACKGROUND_COLOR = (24, 28, 36)
PANEL_COLOR = (33, 38, 48)
TEXT_COLOR = (232, 236, 242)
SUBTITLE_COLOR = (165, 176, 191)
BUTTON_COLOR = (56, 117, 219)
BUTTON_HOVER_COLOR = (75, 136, 238)
EXIT_COLOR = (150, 57, 62)
EXIT_HOVER_COLOR = (185, 71, 77)
ERROR_COLOR = (120, 45, 50)


class MainWindow:
    def __init__(self) -> None:
        self.title_font = pygame.font.Font(None, 40)
        self.body_font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 19)
        self.error_font = pygame.font.Font(None, 21)

    def button_rects(self, screen_width: int) -> Tuple[pygame.Rect, pygame.Rect]:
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
    ) -> None:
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
        if error_message:
            self._draw_error(screen, error_message)

    def _draw_button(
        self,
        screen: pygame.Surface,
        rect: pygame.Rect,
        label: str,
        color: Tuple[int, int, int],
        hover_color: Tuple[int, int, int],
    ) -> None:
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
        room_area = pygame.Rect(
            panel.left + 20,
            panel.top + 54,
            max(0, panel.width - 40),
            max(0, panel.height - 92),
        )
        draw_room(screen, room, room_area, camera)

    def _draw_error(self, screen: pygame.Surface, message: str) -> None:
        max_width = max(80, screen.get_width() - 64)
        lines = []
        current_line = ""
        for word in message.split():
            candidate = "{} {}".format(current_line, word).strip()
            if current_line and self.error_font.size(candidate)[0] > max_width:
                lines.append(current_line)
                current_line = word
            else:
                current_line = candidate
        if current_line:
            lines.append(current_line)

        line_height = self.error_font.get_linesize()
        box_height = line_height * len(lines) + 20
        box = pygame.Rect(
            24,
            screen.get_height() - box_height - 12,
            screen.get_width() - 48,
            box_height,
        )
        pygame.draw.rect(screen, ERROR_COLOR, box, border_radius=8)
        for index, line in enumerate(lines):
            rendered = self.error_font.render(line, True, TEXT_COLOR)
            screen.blit(
                rendered, (box.left + 12, box.top + 10 + index * line_height)
            )
