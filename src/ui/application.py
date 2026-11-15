"""Application lifecycle and event handling."""

from pathlib import Path
from typing import Tuple

import pygame


if __package__ and __package__.startswith("src."):
    from ..room_input import RoomInputError, RoomPlan, load_dxf
else:
    from room_input import RoomInputError, RoomPlan, load_dxf

from .camera import OrbitCamera
from .file_dialog import FileDialogError, choose_dxf_file
from .main_window import MainWindow


DEFAULT_ROOM_PATH = (
    Path(__file__).resolve().parents[2] / "files" / "sala_simples.dxf"
)


def initial_window_size() -> Tuple[int, int]:
    """Choose a large but resizable starting window for the primary display."""
    desktop_sizes = pygame.display.get_desktop_sizes()
    if desktop_sizes and desktop_sizes[0][0] > 0 and desktop_sizes[0][1] > 0:
        desktop_width, desktop_height = desktop_sizes[0]
    else:
        display_info = pygame.display.Info()
        desktop_width, desktop_height = display_info.current_w, display_info.current_h
        if desktop_width <= 0 or desktop_height <= 0:
            return 1100, 700

    width = min(desktop_width, max(640, round(desktop_width * 0.88)))
    height = min(desktop_height, max(480, round(desktop_height * 0.84)))
    return width, height


def _resize_screen(
    screen: pygame.Surface, width: int, height: int
) -> pygame.Surface:
    if width <= 0 or height <= 0 or screen.get_size() == (width, height):
        return screen
    return pygame.display.set_mode((width, height), pygame.RESIZABLE)


def _report_warnings(path: Path, room: RoomPlan) -> None:
    """Print the full list of import warnings; the window shows a summary."""
    for warning in room.warnings:
        print("Aviso ({}): {}".format(path.name, warning))


def run() -> None:
    pygame.init()
    try:
        screen = pygame.display.set_mode(initial_window_size(), pygame.RESIZABLE)
        pygame.display.set_caption("Interior Design Simulator")
        window = MainWindow()
        camera = OrbitCamera()
        clock = pygame.time.Clock()

        current_path = DEFAULT_ROOM_PATH
        error_message = None
        show_warnings = True
        try:
            room = load_dxf(current_path)
        except (OSError, UnicodeError, RoomInputError) as error:
            room = None
            error_message = "Não foi possível carregar {}: {}".format(
                current_path.name, error
            )
        else:
            _report_warnings(current_path, room)

        running = True
        drag_mode = None
        while running:
            button_rects = window.button_rects(screen.get_width())
            for event in pygame.event.get():
                if event.type in (
                    pygame.VIDEORESIZE,
                    pygame.WINDOWRESIZED,
                    pygame.WINDOWSIZECHANGED,
                ):
                    if event.type == pygame.VIDEORESIZE:
                        width, height = event.size
                    else:
                        width, height = event.x, event.y
                    screen = _resize_screen(screen, width, height)
                    button_rects = window.button_rects(screen.get_width())
                elif event.type in (pygame.WINDOWMAXIMIZED, pygame.WINDOWRESTORED):
                    width, height = pygame.display.get_window_size()
                    screen = _resize_screen(screen, width, height)
                    button_rects = window.button_rects(screen.get_width())
                elif event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    camera.reset()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if window.warning_rect and window.warning_rect.collidepoint(
                        event.pos
                    ):
                        show_warnings = False
                        continue
                    if button_rects[1].collidepoint(event.pos):
                        running = False
                        break
                    if button_rects[0].collidepoint(event.pos):
                        try:
                            selected_path = choose_dxf_file()
                        except FileDialogError as error:
                            error_message = str(error)
                            continue

                        if selected_path is None:
                            continue
                        try:
                            selected_room = load_dxf(selected_path)
                        except (OSError, UnicodeError, RoomInputError) as error:
                            error_message = "Não foi possível carregar {}: {}".format(
                                selected_path.name, error
                            )
                        else:
                            room = selected_room
                            current_path = selected_path
                            error_message = None
                            show_warnings = True
                            _report_warnings(current_path, room)
                            camera.reset()
                    else:
                        drag_mode = "pan"
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                    drag_mode = "orbit"
                elif (
                    event.type == pygame.MOUSEBUTTONUP
                    and event.button in (1, 3)
                ):
                    drag_mode = None
                elif event.type == pygame.MOUSEMOTION and drag_mode:
                    if drag_mode == "orbit":
                        camera.orbit(*event.rel)
                    else:
                        camera.pan(*event.rel)
                elif event.type == pygame.MOUSEWHEEL:
                    camera.zoom_by(event.y)

            window.draw(
                screen,
                room,
                current_path,
                error_message,
                camera,
                button_rects,
                show_warnings,
            )
            pygame.display.flip()
            clock.tick(60)
    finally:
        pygame.quit()
