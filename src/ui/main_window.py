"""Main window layout and its 2D interface.

The window is an OpenGL window: the 3D view is drawn on the GPU by
:class:`ui.gl_view.GLRenderer` (:meth:`MainWindow.draw_view`), and
everything else (text, buttons, panels) is drawn with Pygame on a
transparent surface (:meth:`MainWindow.draw`) that is laid over it.

Layout of the window, from top to bottom:

* header: title, name of the open file, "Abrir projeto", "Mapa de lux"
  and "Sol" (editor only), "Primeira pessoa" (or "Voltar" in first-person mode) and
  "Sair" buttons;
* panel: one line with the room summary and, below it, the 3D room view;
  on its right, the furniture sidebar (see ``sidebar``), or in first-person
  mode the render pipeline panel (see ``pipeline_panel``);
* a line with the mouse / keyboard controls (inside the panel, at the bottom);
* optional boxes drawn over the bottom of the window: a red one with the
  last error and a yellow one with the import warnings.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pygame

from .camera import OrbitCamera
from .first_person import FirstPersonCamera
from .furniture_editor import FurnitureEditor
from .pipeline_panel import PipelinePanel
from .gl_view import GLRenderer
from .lux_legend import LuxLegend
from .room_view import FurnitureView
from .sidebar import SELECTED_COLOR, Sidebar
from .sun_gizmo import SunGizmo
from .sun_panel import SunPanel


# Works both as ``python src/main.py`` and as ``python -m src.main``.
if __package__ and __package__.startswith("src."):
    from ..rendering.daylight import Daylight
    from ..rendering.lux_map import LuxGrid, LuxMapPass
    from ..rendering.pipeline import RenderPipeline
    from ..room_input import RoomPlan
    from ..scene.luminaires import PlacedLight
    from ..scene.sun import SunSettings
else:
    from rendering.daylight import Daylight
    from rendering.lux_map import LuxGrid, LuxMapPass
    from rendering.pipeline import RenderPipeline
    from room_input import RoomPlan
    from scene.luminaires import PlacedLight
    from scene.sun import SunSettings


# Colours as (red, green, blue), 0-255.
TRANSPARENT = (0, 0, 0, 0)  # where the interface lets the 3D view show
BACKGROUND_COLOR = (24, 28, 36)
PANEL_COLOR = (33, 38, 48)
TEXT_COLOR = (232, 236, 242)
SUBTITLE_COLOR = (165, 176, 191)
BUTTON_COLOR = (56, 117, 219)
BUTTON_HOVER_COLOR = (75, 136, 238)
EXIT_COLOR = (150, 57, 62)
EXIT_HOVER_COLOR = (185, 71, 77)
LUX_ON_COLOR = (196, 120, 40)
LUX_ON_HOVER_COLOR = (220, 140, 55)
SUN_ON_COLOR = (178, 134, 30)
SUN_ON_HOVER_COLOR = (200, 154, 45)
ERROR_COLOR = (120, 45, 50)
WARNING_COLOR = (112, 84, 28)
# The window lists at most this many warnings; the console has them all.
MAX_WARNINGS_SHOWN = 4
SIDEBAR_WIDTH = 230


@dataclass
class WindowLayout:
    """Where each part of the window goes, for a given window size."""

    open_button: pygame.Rect
    view_button: pygame.Rect  # "Primeira pessoa" / "Voltar"
    exit_button: pygame.Rect
    panel: pygame.Rect  # summary line + 3D view + controls line
    room_area: pygame.Rect  # the 3D view inside the panel
    sidebar: pygame.Rect
    lux_button: pygame.Rect  # "Mapa de lux" (editor only)
    sun_button: pygame.Rect  # "Sol" (editor only)


class MainWindow:
    """Draws the whole window each frame and remembers clickable areas."""

    def __init__(self, sidebar: Sidebar) -> None:
        # ``Font(None, size)`` uses Pygame's built-in default font.
        self.title_font = pygame.font.Font(None, 30)
        self.body_font = pygame.font.Font(None, 20)
        self.small_font = pygame.font.Font(None, 16)
        self.error_font = pygame.font.Font(None, 19)
        self.sidebar = sidebar
        self.pipeline_panel = PipelinePanel()
        # Walls in front of the camera cut low (toggled with C).
        self.cut_walls = True
        # Toggled with the "Mapa de lux" button or L.
        self.lux_map = False
        self.lux_legend = LuxLegend()
        self.sun_panel = SunPanel()  # first person: clock and small plan
        self.sun_gizmo = SunGizmo()  # editor: the sun's path ("Sol" button or S)
        # Clickable area of the warnings box, or None when it is not shown.
        self.warning_rect: Optional[pygame.Rect] = None

    def layout(self, size: Tuple[int, int]) -> WindowLayout:
        """Rectangles of every part of the window for a window of ``size``.

        ``max(1, ...)`` keeps the sizes valid when the window is tiny.
        """
        width, height = size
        exit_rect = pygame.Rect(max(16, width - 88), 16, 64, 32)
        view_rect = pygame.Rect(max(16, exit_rect.left - 142), 16, 130, 32)
        lux_rect = pygame.Rect(max(16, view_rect.left - 122), 16, 110, 32)
        sun_rect = pygame.Rect(max(16, lux_rect.left - 72), 16, 60, 32)
        open_rect = pygame.Rect(max(16, sun_rect.left - 132), 16, 120, 32)
        panel = pygame.Rect(
            24, 64, max(1, width - 48 - SIDEBAR_WIDTH - 12), max(1, height - 80)
        )
        sidebar = pygame.Rect(panel.right + 12, 64, SIDEBAR_WIDTH, panel.height)
        # The 3D view sits between the summary line and the controls line.
        room_area = pygame.Rect(
            panel.left + 12,
            panel.top + 34,
            max(0, panel.width - 24),
            max(0, panel.height - 62),
        )
        return WindowLayout(
            open_rect, view_rect, exit_rect, panel, room_area, sidebar, lux_rect, sun_rect
        )

    def draw(
        self,
        screen: pygame.Surface,
        room: Optional[RoomPlan],
        current_path: Path,
        error_message: Optional[str],
        camera: OrbitCamera,
        editor: FurnitureEditor,
        show_warnings: bool = True,
        first_person: Optional[FirstPersonCamera] = None,
        pipeline: Optional[RenderPipeline] = None,
        mouse_locked: bool = False,
        lux: Optional[LuxGrid] = None,
        sun: Optional[SunSettings] = None,
        daylight: Optional[Daylight] = None,
        aimed_light: Optional[PlacedLight] = None,
    ) -> None:
        """Draw the 2D interface of one frame (everything but the 3D view,
        whose rectangle is left transparent; see :meth:`draw_view`).

        Args:
            screen: Surface to draw on (with per-pixel alpha), the size of
                the window.
            room: Room to show, or ``None`` if no room is loaded.
            current_path: File whose name is shown under the title.
            error_message: Last error, shown in a red box (``None``: no box).
            camera: Camera of the editor's 3D view.
            editor: Furniture of the room, selection and dragged piece.
            show_warnings: Whether to show the warnings box (if any).
            first_person: In first-person mode, the walking camera;
                ``None`` in the editor.
            pipeline: The render pipeline, whose passes are listed in
                first-person mode.
            mouse_locked: In first person, whether the mouse is captured
                (otherwise a hint says how to capture it again).
            lux: The lux map shown in the editor, or ``None``.
            sun: The sun's settings (clock in first person, path in the
                editor).
            daylight: What that sun gives in this frame.
            aimed_light: In first person, the light a click would switch.
        """
        layout = self.layout(screen.get_size())
        lights = editor.layout.lights if editor.layout is not None else ()
        # Header.
        screen.fill(BACKGROUND_COLOR)
        title = self.title_font.render("Interior Design Simulator", True, TEXT_COLOR)
        screen.blit(title, (24, 21))
        screen.blit(
            self.body_font.render(current_path.name, True, SUBTITLE_COLOR),
            (24 + title.get_width() + 16, 25),
        )
        if first_person is None:
            self._draw_button(
                screen, layout.open_button, "Abrir projeto", BUTTON_COLOR, BUTTON_HOVER_COLOR
            )
        if room is not None and first_person is None:
            on = self.lux_map
            self._draw_button(
                screen,
                layout.lux_button,
                "Mapa de lux",
                LUX_ON_COLOR if on else BUTTON_COLOR,
                LUX_ON_HOVER_COLOR if on else BUTTON_HOVER_COLOR,
            )
            on = self.sun_gizmo.visible
            self._draw_button(
                screen,
                layout.sun_button,
                "Sol",
                SUN_ON_COLOR if on else BUTTON_COLOR,
                SUN_ON_HOVER_COLOR if on else BUTTON_HOVER_COLOR,
            )
        if room is not None:
            self._draw_button(
                screen,
                layout.view_button,
                "Voltar" if first_person is not None else "Primeira pessoa",
                BUTTON_COLOR,
                BUTTON_HOVER_COLOR,
            )
        self._draw_button(
            screen, layout.exit_button, "Sair", EXIT_COLOR, EXIT_HOVER_COLOR
        )

        panel = layout.panel
        pygame.draw.rect(screen, PANEL_COLOR, panel, border_radius=12)

        if room is not None:
            self._draw_room_summary(screen, panel, room)
            # A hole in the interface: the 3D view drawn below shows here.
            screen.fill(TRANSPARENT, layout.room_area)
            if first_person is not None and not mouse_locked:
                self._draw_hint(
                    screen, layout.room_area, "Clica na vista para controlar a câmara"
                )
            if first_person is not None:
                self._draw_aim(screen, layout.room_area, mouse_locked, aimed_light)
        else:
            message = self.body_font.render(
                "Abre um ficheiro DXF para visualizar a sala.", True, SUBTITLE_COLOR
            )
            screen.blit(message, message.get_rect(center=panel.center))

        if first_person is not None and pipeline is not None:
            self.pipeline_panel.draw(screen, layout.sidebar, pipeline, lights)
            controls = (
                "WASD / setas: andar   Shift: correr   Rato: olhar   "
                "Esc: soltar o rato   Clique na vista: prender o rato   "
                "Clique numa luz: ligar / desligar   "
                "Q/E: hora   G: vista G-buffer"
            )
        else:
            self.sidebar.draw(
                screen, layout.sidebar, editor.selected, editor.selection_note(), lights
            )
            controls = (
                "Direito: orbitar   Roda: zoom   R: repor vista   "
                "C: paredes   L: mapa de lux   S: sol   Q/E: rodar   Delete: apagar   "
                "Clique na luz selecionada: ligar / desligar"
            )
        screen.blit(
            self.small_font.render(controls, True, SUBTITLE_COLOR),
            (panel.left + 14, panel.bottom - 20),
        )

        if room is not None and first_person is None and lux is not None:
            self.lux_legend.draw(screen, layout.room_area, lux)
        else:
            self.lux_legend.hide()
        if room is None or sun is None:
            pass
        elif first_person is None:
            self.sun_gizmo.draw(
                screen, layout.room_area, camera, room, sun, self.body_font
            )
        else:
            self.sun_panel.draw(
                screen, layout.room_area, sun, daylight, room, first_person.player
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

    def draw_view(
        self,
        renderer: GLRenderer,
        layout: WindowLayout,
        room: Optional[RoomPlan],
        camera: OrbitCamera,
        editor: FurnitureEditor,
        first_person: Optional[FirstPersonCamera] = None,
        image=None,
        lux: Optional[LuxMapPass] = None,
    ) -> None:
        """Draw the 3D view in ``layout.room_area`` with ``renderer``.

        In first person, ``image`` is the render pipeline's output (a
        ``moderngl.Texture``); when there is one it is shown instead of
        the preview. In the editor, the camera's fit is updated, so the
        mouse picking matches what is on screen; ``lux`` colours the
        surfaces by their lux.
        """
        if room is None:
            return
        area = layout.room_area
        if first_person is not None:
            if image is not None:
                renderer.draw_texture(image, area)
                return
            pieces = editor.layout.items if editor.layout else []
            renderer.draw_first_person(
                room,
                area,
                first_person,
                [FurnitureView(item) for item in pieces],
                editor.light_views(),
            )
        else:
            renderer.draw_orbit(
                room,
                area,
                camera,
                editor.views(),
                self.cut_walls,
                editor.player_view(),
                editor.light_views(),
                lux,
                self.sun_gizmo.fit_points(room) if self.sun_gizmo.visible else (),
            )

    def _draw_aim(
        self,
        screen: pygame.Surface,
        area: pygame.Rect,
        mouse_locked: bool,
        light: Optional[PlacedLight],
    ) -> None:
        """First person: a small dot where the captured mouse points, and
        what a click does when that is a light."""
        color = SELECTED_COLOR if light is not None else TEXT_COLOR
        if mouse_locked:
            pygame.draw.circle(screen, (16, 19, 26), area.center, 4)
            pygame.draw.circle(screen, color, area.center, 6 if light is not None else 3, 2)
        if light is not None:
            text = "Clica para {}: {}".format("desligar" if light.on else "ligar", light.preset.name)
            label = self.body_font.render(text, True, color)
            box = label.get_rect(midbottom=(area.centerx, area.bottom - 24)).inflate(20, 12)
            pygame.draw.rect(screen, (16, 19, 26, 190), box, border_radius=8)
            screen.blit(label, label.get_rect(center=box.center))

    def _draw_hint(self, screen: pygame.Surface, area: pygame.Rect, text: str) -> None:
        """A short message on a dark, half-transparent label, centred over
        the 3D view."""
        label = self.body_font.render(text, True, TEXT_COLOR)
        box = label.get_rect(center=area.center).inflate(28, 16)
        pygame.draw.rect(screen, (16, 19, 26, 190), box, border_radius=8)
        screen.blit(label, label.get_rect(center=box.center))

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
            if pygame.mouse.get_visible() and rect.collidepoint(pygame.mouse.get_pos())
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
    ) -> None:
        """Draw the summary line (size, area, ceiling height) at the top of the panel."""
        min_x, min_y, max_x, max_y = room.bounds
        summary = "{:.2f} x {:.2f} m    {:.2f} m²    pé-direito {:.2f} m".format(
            max_x - min_x, max_y - min_y, room.area_m2, room.wall_height
        )
        screen.blit(
            self.body_font.render(summary, True, TEXT_COLOR),
            (panel.left + 14, panel.top + 12),
        )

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
