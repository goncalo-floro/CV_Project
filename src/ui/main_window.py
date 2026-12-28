"""Main window layout and its 2D interface.

The window is an OpenGL window: the 3D view is drawn on the GPU by
:class:`ui.gl_view.GLRenderer` (:meth:`MainWindow.draw_view`), and
everything else (text, buttons, panels) is drawn with Pygame on a
transparent surface (:meth:`MainWindow.draw`) that is laid over it.

Layout of the window, from top to bottom:

* header: title, name of the open file, "Abrir projeto", "Mapa de lux"
  and "Sol" (editor only), "Primeira pessoa" (or "Voltar" in first-person mode), the
  full screen button (first person only) and the button that hides / shows
  the side panel;
* the 3D room view, with the room summary, the messages (last error,
  import warnings) and the lux legend laid over it; on its right, the
  furniture sidebar (see ``sidebar``), or in first-person mode the render
  pipeline panel (see ``pipeline_panel``);
* the mouse / keyboard controls.

Everything adapts to the window size (:meth:`MainWindow.layout`): sizes
follow the interface scale (see ``theme``); in a narrow window the header
buttons lose their labels (a tooltip shows them), the controls wrap, and
the side panel starts hidden. In full screen (first person only) there is
nothing but the 3D view.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import pygame

from . import theme
from .camera import OrbitCamera
from .first_person import FirstPersonCamera
from .furniture_editor import FurnitureEditor
from .pipeline_panel import PipelinePanel
from .gl_view import GLRenderer
from .lux_legend import LuxLegend
from .room_view import FurnitureView
from .sidebar import Sidebar
from .sun_gizmo import SunGizmo
from .sun_panel import SunPanel
from .theme import px


# Works both as ``python src/main.py`` and as ``python -m src.main``.
if __package__ and __package__.startswith("src."):
    from ..rendering.daylight import Daylight
    from ..rendering.lux_map import LuxGrid, LuxMapPass
    from ..rendering.pipeline import RenderPipeline
    from ..room_input import RoomPlan
    from ..scene.doors import InteriorDoor
    from ..scene.luminaires import PlacedLight
    from ..scene.sun import SunSettings
else:
    from rendering.daylight import Daylight
    from rendering.lux_map import LuxGrid, LuxMapPass
    from rendering.pipeline import RenderPipeline
    from room_input import RoomPlan
    from scene.doors import InteriorDoor
    from scene.luminaires import PlacedLight
    from scene.sun import SunSettings


TRANSPARENT = (0, 0, 0, 0)  # where the interface lets the 3D view show
# The window lists at most this many warnings; the console has them all.
MAX_WARNINGS_SHOWN = 4
# Below this width (in ``px`` units) the side panel starts hidden.
_NARROW_WINDOW = 640
_NOWHERE = pygame.Rect(0, 0, 0, 0)  # parts that are not shown: never clicked

# (keys, what they do), most useful first: the last ones are dropped when
# there is no room for all of them.
_EDITOR_CONTROLS = (
    ("Arrastar", "mover vista"),
    ("Botão direito", "orbitar"),
    ("Roda", "zoom"),
    ("Q / E", "rodar"),
    ("Delete", "apagar"),
    ("R", "repor vista"),
    ("C", "paredes"),
    ("L", "mapa de lux"),
    ("S", "sol"),
    ("Tab", "painel"),
    ("Clique na luz selecionada", "ligar / desligar"),
)
_WALK_CONTROLS = (
    ("WASD / setas", "andar"),
    ("Rato", "olhar"),
    ("Q / E", "hora"),
    ("Esc", "soltar o rato"),
    ("Clique na vista", "prender o rato"),
    ("Shift", "correr"),
    ("Clique numa luz", "ligar / desligar"),
    ("Clique numa porta", "abrir / fechar"),
    ("F", "ecrã inteiro"),
    ("G", "vista G-buffer"),
    ("Tab", "painel"),
)


@dataclass
class WindowLayout:
    """Where each part of the window goes, for a given window size.

    Parts that are not shown have an empty rectangle.
    """

    open_button: pygame.Rect
    lux_button: pygame.Rect  # "Mapa de lux" (editor only)
    sun_button: pygame.Rect  # "Sol" (editor only)
    view_button: pygame.Rect  # "Primeira pessoa" / "Voltar"
    fullscreen_button: pygame.Rect  # first person only
    sidebar_button: pygame.Rect  # hides / shows the side panel
    compact: bool  # header buttons without labels
    title_area: pygame.Rect  # what the buttons leave free in the header
    room_area: pygame.Rect  # the 3D view
    sidebar: pygame.Rect
    controls: List[Tuple[pygame.Rect, str, str]]  # (where, keys, action)


class MainWindow:
    """Draws the whole window each frame and remembers clickable areas."""

    def __init__(self, sidebar: Sidebar) -> None:
        self.sidebar = sidebar
        self.pipeline_panel = PipelinePanel()
        # Side panel shown / hidden by the user (button or Tab); ``None``
        # until then: shown if the window is wide enough.
        self._sidebar_open: Optional[bool] = None
        # First person in full screen: only the 3D view is shown.
        self.fullscreen = False
        # Walls in front of the camera cut low (toggled with C).
        self.cut_walls = True
        # Toggled with the "Mapa de lux" button or L.
        self.lux_map = False
        self.lux_legend = LuxLegend()
        self.sun_panel = SunPanel()  # first person: clock and small plan
        self.sun_gizmo = SunGizmo()  # editor: the sun's path ("Sol" button or S)
        # Clickable area of the warnings box, or None when it is not shown.
        self.warning_rect: Optional[pygame.Rect] = None
        self.error_rect: Optional[pygame.Rect] = None  # same, for the error

    def toggle_sidebar(self, size: Tuple[int, int]) -> None:
        """Hide the side panel, or show it again, in a window of ``size``."""
        self._sidebar_open = not self._sidebar_shown(size)

    def _sidebar_shown(self, size: Tuple[int, int]) -> bool:
        if self._sidebar_open is not None:
            return self._sidebar_open
        theme.set_window_size(size)
        return size[0] >= px(_NARROW_WINDOW)

    def layout(self, size: Tuple[int, int], first_person: bool = False) -> WindowLayout:
        """Rectangles of every part of the window for a window of ``size``.

        Also sets the interface scale. ``max(1, ...)`` keeps the sizes
        valid when the window is tiny.
        """
        theme.set_window_size(size)
        width, height = size
        if self.fullscreen:
            view = pygame.Rect(0, 0, max(1, width), max(1, height))
            return WindowLayout(
                open_button=_NOWHERE,
                lux_button=_NOWHERE,
                sun_button=_NOWHERE,
                view_button=_NOWHERE,
                fullscreen_button=_NOWHERE,
                sidebar_button=_NOWHERE,
                compact=False,
                title_area=_NOWHERE,
                room_area=view,
                sidebar=_NOWHERE,
                controls=[],
            )
        margin, gap = px(14), px(8)
        header_height, button_height = px(58), px(34)

        # Header buttons, from right to left; without labels if with them
        # there would be little room left for the title.
        labels = [] if first_person else ["Abrir projeto", "Mapa de lux", "Sol"]
        labels.append(_view_label(first_person))
        labelled = sum(theme.button_width(label) + gap for label in labels)
        icons = (2 if first_person else 1) * (button_height + gap)
        compact = labelled + icons + px(150) > width - 2 * margin
        right = width - margin
        top = (header_height - button_height) // 2

        def place(label: str = "") -> pygame.Rect:
            nonlocal right
            wide = label and not compact
            button_width = theme.button_width(label) if wide else button_height
            rect = pygame.Rect(right - button_width, top, button_width, button_height)
            right = rect.left - gap
            return rect

        sidebar_button = place()
        fullscreen_button = place() if first_person else _NOWHERE
        view_button = place(labels[-1])
        sun_button = _NOWHERE if first_person else place(labels[2])
        lux_button = _NOWHERE if first_person else place(labels[1])
        open_button = _NOWHERE if first_person else place(labels[0])
        title_area = pygame.Rect(margin, 0, max(0, right - margin), header_height)

        # Controls at the bottom: up to two lines, one in a short window,
        # none in a tiny one.
        max_lines = 2 if height >= px(560) else 1 if height >= px(300) else 0
        controls, controls_height = _place_controls(
            _WALK_CONTROLS if first_person else _EDITOR_CONTROLS, size, max_lines
        )

        body_height = max(1, height - header_height - controls_height)
        room_right = width - margin
        sidebar = _NOWHERE
        if self._sidebar_shown(size):
            sidebar_width = min(px(260), max(px(190), round(width * 0.34)), width // 2)
            sidebar = pygame.Rect(
                room_right - sidebar_width, header_height, sidebar_width, body_height
            )
            room_right = sidebar.left - px(10)
        room_area = pygame.Rect(
            margin, header_height, max(1, room_right - margin), body_height
        )
        return WindowLayout(
            open_button,
            lux_button,
            sun_button,
            view_button,
            fullscreen_button,
            sidebar_button,
            compact,
            title_area,
            room_area,
            sidebar,
            controls,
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
        aimed: Optional[Union[PlacedLight, InteriorDoor]] = None,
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
            aimed: In first person, the light or door a click would switch.
        """
        layout = self.layout(screen.get_size(), first_person is not None)
        if self.fullscreen:
            screen.fill(TRANSPARENT)
            self.sidebar.hide()
            self.pipeline_panel.hide()
            self.lux_legend.hide()
            self.error_rect = self.warning_rect = None
            return
        lights = editor.layout.lights if editor.layout is not None else ()
        area = layout.room_area
        screen.fill(theme.BACKGROUND_COLOR)

        if room is not None:
            # A hole in the interface: the 3D view drawn below shows here.
            screen.fill(TRANSPARENT, area)
            theme.round_corners(screen, area, theme.BACKGROUND_COLOR, 12)
        else:
            theme.box(screen, area, theme.SURFACE_COLOR, 12)

        # Nothing drawn over the view may leave it.
        screen.set_clip(area)
        if room is None:
            lines = theme.wrap(
                "Abre um ficheiro DXF para visualizar a sala.", "body", area.width - px(40)
            )
            line_height = theme.font("body").get_linesize()
            for index, line in enumerate(lines):
                theme.text(
                    screen, line, "body", theme.MUTED_COLOR,
                    center=(area.centerx, area.centery + index * line_height),
                )
        elif first_person is not None:
            if not mouse_locked:
                self._draw_label(
                    screen, area, area.centery, "Clica na vista para controlar a câmara"
                )
            self._draw_aim(screen, area, mouse_locked, aimed)
        if room is not None and first_person is None and lux is not None:
            self.lux_legend.draw(screen, area, lux)
        else:
            self.lux_legend.hide()
        if room is None or sun is None:
            pass
        elif first_person is None:
            self.sun_gizmo.draw(screen, area, camera, room, sun, theme.font("small"))
        else:
            self.sun_panel.draw(screen, area, sun, daylight, room, first_person.player)

        # Along the top of the view: the summary, then the messages.
        top = area.top + px(12)
        # In first person, hiding the side panel hides the summary too.
        if room is not None and (first_person is None or layout.sidebar.width):
            top = self._draw_room_summary(screen, area, room).bottom + px(8)
        self.error_rect = self.warning_rect = None
        if error_message:
            self.error_rect = self._draw_message(
                screen, area, [error_message], theme.DANGER_COLOR, top
            )
            top = self.error_rect.bottom + px(8)
        if room is not None and room.warnings and show_warnings:
            self.warning_rect = self._draw_message(
                screen, area, _warning_lines(room.warnings), theme.WARNING_COLOR, top
            )
        screen.set_clip(None)

        if not layout.sidebar.width:
            self.sidebar.hide()
            self.pipeline_panel.hide()
        elif first_person is not None and pipeline is not None:
            self.sidebar.hide()
            self.pipeline_panel.draw(screen, layout.sidebar, pipeline, lights)
        else:
            self.pipeline_panel.hide()
            self.sidebar.draw(
                screen, layout.sidebar, editor.selected, editor.selection_note(), lights
            )

        for rect, keys, action in layout.controls:
            _draw_control(screen, rect, keys, action)
        self._draw_header(screen, layout, room is not None, current_path, first_person is not None)
        theme.update_cursor()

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
        aimed: Optional[Union[PlacedLight, InteriorDoor]],
    ) -> None:
        """First person: a small dot where the captured mouse points, and
        what a click does when that is a light or a door."""
        color = theme.HIGHLIGHT_COLOR if aimed is not None else theme.TEXT_COLOR
        if mouse_locked:
            pygame.draw.circle(screen, theme.OVERLAY_COLOR[:3], area.center, px(4))
            pygame.draw.circle(
                screen, color, area.center, px(6 if aimed is not None else 3), px(2)
            )
        if aimed is not None:
            if isinstance(aimed, InteriorDoor):
                text = "Clica para {} a porta".format("fechar" if aimed.is_open else "abrir")
            else:
                text = "Clica para {}: {}".format("desligar" if aimed.on else "ligar", aimed.preset.name)
            self._draw_label(screen, area, area.bottom - px(40), text, color)

    def _draw_label(
        self,
        screen: pygame.Surface,
        area: pygame.Rect,
        centre_y: int,
        text: str,
        color: theme.Color = theme.TEXT_COLOR,
    ) -> None:
        """A short message on a dark, half-transparent label, centred
        horizontally over the 3D view."""
        text = theme.fit(text, "body", area.width - px(48))
        width, height = theme.font("body").size(text)
        box = pygame.Rect(0, 0, width + px(28), height + px(14))
        box.center = (area.centerx, centre_y)
        theme.box(screen, box, theme.OVERLAY_COLOR, 8)
        theme.text(screen, text, "body", color, center=box.center)

    def _draw_header(
        self,
        screen: pygame.Surface,
        layout: WindowLayout,
        has_room: bool,
        path: Path,
        first_person: bool,
    ) -> None:
        """Title, file name and buttons; then the tooltip of the button
        under the mouse, if it has no label."""
        area = layout.title_area
        title = "Interior Design Simulator"
        left = area.left
        # In a narrow window the file name matters more than the title.
        if theme.font("title").size(title)[0] + px(90) <= area.width:
            shown = theme.text(
                screen, title, "title", theme.TEXT_COLOR, midleft=(left, area.centery)
            )
            left = shown.right + px(14)
        name = theme.fit(path.name, "body", area.right - left - px(8))
        theme.text(screen, name, "body", theme.MUTED_COLOR, midleft=(left, area.centery))

        panel_label = "Esconder painel (Tab)" if layout.sidebar.width else "Mostrar painel (Tab)"
        buttons = [
            # (where, label, icon, style, enabled, whether the label is shown)
            (layout.open_button, "Abrir projeto", "open", theme.NEUTRAL, True, True),
            (
                layout.lux_button,
                "Mapa de lux",
                "lux",
                theme.ACTIVE if self.lux_map else theme.NEUTRAL,
                has_room,
                True,
            ),
            (
                layout.sun_button,
                "Sol",
                "sun",
                theme.ACTIVE if self.sun_gizmo.visible else theme.NEUTRAL,
                has_room,
                True,
            ),
            (
                layout.view_button,
                _view_label(first_person),
                "back" if first_person else "person",
                theme.PRIMARY if has_room else theme.NEUTRAL,
                has_room,
                True,
            ),
            (
                layout.fullscreen_button,
                "Ecrã inteiro (F), Esc para sair",
                "fullscreen",
                theme.NEUTRAL,
                has_room,
                False,
            ),
            (layout.sidebar_button, panel_label, "sidebar", theme.NEUTRAL, True, False),
        ]
        for rect, label, icon, style, enabled, labelled in buttons:
            if not rect.width:
                continue
            labelled = labelled and not layout.compact
            over = theme.button(screen, rect, label if labelled else "", style, icon, enabled)
            if over and not labelled:
                self._draw_tooltip(screen, rect, label)

    def _draw_tooltip(self, screen: pygame.Surface, rect: pygame.Rect, label: str) -> None:
        """``label`` under the button ``rect``, kept inside the window."""
        width, height = theme.font("small").size(label)
        box = pygame.Rect(0, rect.bottom + px(6), width + px(16), height + px(8))
        box.centerx = rect.centerx
        box.right = min(box.right, screen.get_width() - px(6))
        theme.box(screen, box, theme.CARD_HOVER_COLOR, 6)
        theme.text(screen, label, "small", theme.TEXT_COLOR, center=box.center)

    def _draw_room_summary(
        self, screen: pygame.Surface, area: pygame.Rect, room: RoomPlan
    ) -> pygame.Rect:
        """Size, floor area and ceiling height, in the view's top left corner."""
        min_x, min_y, max_x, max_y = room.bounds
        summary = "{:.2f} × {:.2f} m   ·   {:.2f} m²   ·   pé-direito {:.2f} m".format(
            max_x - min_x, max_y - min_y, room.area_m2, room.wall_height
        )
        summary = theme.fit(summary, "body", area.width - px(48))
        width, height = theme.font("body").size(summary)
        box = pygame.Rect(
            area.left + px(12), area.top + px(12), width + px(24), height + px(10)
        )
        theme.box(screen, box, theme.OVERLAY_COLOR, 8)
        theme.text(screen, summary, "body", theme.TEXT_COLOR, center=box.center)
        return box

    def _draw_message(
        self,
        screen: pygame.Surface,
        area: pygame.Rect,
        paragraphs: Sequence[str],
        color: theme.Color,
        top: int,
    ) -> pygame.Rect:
        """Draw word-wrapped paragraphs in a box over the view, from ``top``
        down; clicking the box closes it (the "x" says so).

        Paragraphs starting with ``-`` are list items: their continuation
        lines are indented. Returns the rectangle of the box.
        """
        padding, close = px(12), px(16)
        width = max(1, min(px(620), area.width - 2 * px(12)))
        text_width = max(1, width - 3 * padding - close)
        lines = [
            line
            for paragraph in paragraphs
            for line in theme.wrap(
                paragraph, "body", text_width, "   " if paragraph.startswith("-") else ""
            )
        ]
        line_height = theme.font("body").get_linesize()
        # Too many lines for the view: the last one shown ends in "…".
        visible = max(1, (area.bottom - px(12) - top - 2 * padding) // line_height)
        if len(lines) > visible:
            lines = lines[: visible - 1] + [
                theme.fit(lines[visible - 1] + " " + "…" * 3, "body", text_width)
            ]
        box = pygame.Rect(
            area.left + px(12), top, width, line_height * len(lines) + 2 * padding
        )
        over = theme.hovered(box, area)
        theme.box(screen, box, color, 8)
        screen.blit(
            theme.icon("close", close, theme.TEXT_COLOR if over else theme.MUTED_COLOR),
            (box.right - padding - close, box.top + padding),
        )
        for index, line in enumerate(lines):
            theme.text(
                screen, line, "body", theme.TEXT_COLOR,
                topleft=(box.left + padding, box.top + padding + index * line_height),
            )
        return box


def _view_label(first_person: bool) -> str:
    return "Voltar" if first_person else "Primeira pessoa"


def _place_controls(
    controls: Sequence[Tuple[str, str]], size: Tuple[int, int], max_lines: int
) -> Tuple[List[Tuple[pygame.Rect, str, str]], int]:
    """Lay the controls out in at most ``max_lines`` lines at the bottom of
    the window; returns them with their rectangles, and the total height."""
    margin, gap, line_height = px(14), px(16), px(24)
    measure = theme.font("small").size
    placed = []
    left, line = margin, 0
    for keys, action in controls:
        width = measure(keys)[0] + px(12) + px(6) + measure(action)[0]
        if left > margin and left + width > size[0] - margin:
            left, line = margin, line + 1
        if line >= max_lines or left + width > size[0] - margin:
            break
        placed.append((pygame.Rect(left, line * line_height, width, line_height), keys, action))
        left += width + gap
    if not placed:
        return [], margin
    padding = px(8)
    lines_height = placed[-1][0].bottom
    top = size[1] - padding - lines_height
    placed = [(rect.move(0, top), keys, action) for rect, keys, action in placed]
    return placed, lines_height + 2 * padding


def _draw_control(screen: pygame.Surface, rect: pygame.Rect, keys: str, action: str) -> None:
    """The keys on a small key cap, then what they do."""
    cap = pygame.Rect(rect.left, 0, theme.font("small").size(keys)[0] + px(12), px(19))
    cap.centery = rect.centery
    theme.box(screen, cap, theme.CARD_COLOR, 5)
    theme.text(screen, keys, "small", theme.TEXT_COLOR, center=cap.center)
    theme.text(
        screen, action, "small", theme.MUTED_COLOR, midleft=(cap.right + px(6), rect.centery)
    )


def _warning_lines(warnings: Sequence[str]) -> List[str]:
    """Paragraphs for the warnings box: a header, the first few warnings
    as list items, and a note about how many more there are."""
    count = len(warnings)
    lines = [
        "{} aviso{} ao carregar; os elementos com problemas foram ignorados "
        "ou corrigidos e o resto da sala foi carregado.".format(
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
