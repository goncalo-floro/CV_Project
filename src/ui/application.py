"""Application lifecycle and event handling.

:func:`run` owns the main loop: it creates the Pygame window, loads the
default room, and then, 60 times per second, processes the input events
(mouse, keyboard, window resizes) and redraws the whole window.

The window is an OpenGL window (Pygame creates it, ModernGL draws in it):
the 3D view is drawn on the GPU, and the 2D interface is drawn with Pygame
on an off-screen surface that is laid over it (see ``ui.gl_view``).
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import moderngl
import pygame


# The imports work both when the program is started as ``python src/main.py``
# (``room_input`` is a top-level package) and as ``python -m src.main``
# (everything lives inside the ``src`` package).
if __package__ and __package__.startswith("src."):
    from ..rendering.daylight import daylight_for
    from ..rendering.lux_map import PLANE_LIMITS, lux_pass_of, update_lux
    from ..rendering.pipeline import Frame, RenderPipeline
    from ..rendering.scene_lights import shadow_lights
    from ..room_input import RoomInputError, RoomPlan, load_dxf
    from ..scene.catalog import CatalogError, load_catalog
    from ..scene.doors import InteriorDoor
    from ..scene.luminaires import PlacedLight, load_light_presets
    from ..scene.sun import SunSettings
else:
    from rendering.daylight import daylight_for
    from rendering.lux_map import PLANE_LIMITS, lux_pass_of, update_lux
    from rendering.pipeline import Frame, RenderPipeline
    from rendering.scene_lights import shadow_lights
    from room_input import RoomInputError, RoomPlan, load_dxf
    from scene.catalog import CatalogError, load_catalog
    from scene.doors import InteriorDoor
    from scene.luminaires import PlacedLight, load_light_presets
    from scene.sun import SunSettings

from .camera import OrbitCamera
from .file_dialog import FileDialogError, choose_dxf_file
from .first_person import FirstPersonCamera
from .furniture_editor import FurnitureEditor
from .gl_view import GLRenderer
from .main_window import MainWindow
from .sidebar import Sidebar
from .theme import BACKGROUND_COLOR


# Holding Q / E keeps rotating (or, in first person, moving the sun): first
# repeat after this delay, then one step (15 degrees or 15 minutes) every
# interval (milliseconds).
ROTATE_REPEAT_DELAY = 350
ROTATE_REPEAT_INTERVAL = 80
_ROTATE_KEYS = {pygame.K_q: -1, pygame.K_e: 1}

# First-person movement keys: (forward, right) contribution of each.
_MOVE_KEYS = {
    pygame.K_w: (1, 0),
    pygame.K_UP: (1, 0),
    pygame.K_s: (-1, 0),
    pygame.K_DOWN: (-1, 0),
    pygame.K_d: (0, 1),
    pygame.K_RIGHT: (0, 1),
    pygame.K_a: (0, -1),
    pygame.K_LEFT: (0, -1),
}

# Room shown when the application starts: <project>/files/sala_complexa.dxf.
DEFAULT_ROOM_PATH = (
    Path(__file__).resolve().parents[2] / "files" / "sala_complexa.dxf"
)


def initial_window_size() -> Tuple[int, int]:
    """Choose a large but resizable starting window for the primary display.

    The window takes about 88% x 84% of the desktop (but at least
    640 x 480). If the desktop size cannot be found, 1100 x 700 is used.
    """
    desktop_sizes = pygame.display.get_desktop_sizes()
    if desktop_sizes and desktop_sizes[0][0] > 0 and desktop_sizes[0][1] > 0:
        desktop_width, desktop_height = desktop_sizes[0]
    else:
        # Older fallback API; it may also report 0 on some systems.
        display_info = pygame.display.Info()
        desktop_width, desktop_height = display_info.current_w, display_info.current_h
        if desktop_width <= 0 or desktop_height <= 0:
            return 1100, 700

    width = min(desktop_width, max(640, round(desktop_width * 0.88)))
    height = min(desktop_height, max(480, round(desktop_height * 0.84)))
    return width, height


_WINDOW_FLAGS = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE


def _open_window(size: Tuple[int, int]) -> moderngl.Context:
    """Open the OpenGL window (OpenGL 3.3 core) and return its context.

    4x multisampling (smoother edges) is asked for first; if the driver
    refuses it, the window is opened without it.
    """
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE
    )
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    try:
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
        pygame.display.set_mode(size, _WINDOW_FLAGS)
    except pygame.error:
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
        pygame.display.set_mode(size, _WINDOW_FLAGS)
    return moderngl.create_context(require=330)


def _window_size() -> Tuple[int, int]:
    """Current size of the window (an OpenGL window resizes by itself)."""
    width, height = pygame.display.get_window_size()
    return max(1, width), max(1, height)


def _lock_mouse(locked: bool, anchor: Tuple[int, int]) -> None:
    """Capture the mouse for the first-person view, or give it back.

    Captured, the cursor is hidden, kept inside the window and put on
    ``anchor`` (the centre of the 3D view); every frame
    :func:`_mouse_look` turns how far it moved into a camera turn and puts
    it back there, so it never wanders over the buttons. Movements still
    queued from before the change are dropped, so the view does not jump.
    """
    pygame.mouse.set_visible(not locked)
    pygame.event.set_grab(locked)
    if locked:
        pygame.mouse.set_pos(anchor)
    pygame.event.clear(pygame.MOUSEMOTION)


def _mouse_look(walker: FirstPersonCamera, anchor: Tuple[int, int]) -> None:
    """Turn the camera by how far the captured mouse moved from ``anchor``
    since the last frame, then put the mouse back on ``anchor``."""
    x, y = pygame.mouse.get_pos()
    dx, dy = x - anchor[0], y - anchor[1]
    if dx or dy:
        walker.look(dx, dy)
        pygame.mouse.set_pos(anchor)


def _set_fullscreen(window: MainWindow, on: bool) -> None:
    """First person: only the 3D view, on the whole screen, or back to the
    window. The interface surface follows the new size by itself."""
    if window.fullscreen != on:
        window.fullscreen = on
        pygame.display.toggle_fullscreen()


def _aimed_at(
    pos: Tuple[int, int],
    area: pygame.Rect,
    walker: FirstPersonCamera,
    editor: FurnitureEditor,
    pipeline: RenderPipeline,
) -> Optional[Union[PlacedLight, InteriorDoor]]:
    """First person: the light or the inner door seen at the window pixel
    ``pos``, if any (both have ``toggle``)."""
    if editor.layout is None or not area.collidepoint(pos):
        return None
    lights, doors = editor.layout.lights, editor.layout.doors.doors
    if not lights and not doors:
        return None
    surface = pipeline.surface_at(
        (pos[0] - area.left) / area.width, (pos[1] - area.top) / area.height
    )
    return walker.light_at(pos, area, lights, surface) or walker.door_at(pos, area, doors, surface)


def _move_work_plane(pipeline: RenderPipeline, step: int) -> None:
    """Move the lux map's work plane one step up (1) or down (-1)."""
    lux_pass = lux_pass_of(pipeline)
    if lux_pass is None:
        return
    low, high, size = PLANE_LIMITS
    height = lux_pass.plane_height + step * size
    lux_pass.plane_height = round(min(high, max(low, height)), 2)


def _report_warnings(path: Path, room: RoomPlan) -> None:
    """Print the full list of import warnings; the window shows a summary."""
    for warning in room.warnings:
        print("Aviso ({}): {}".format(path.name, warning))


def run() -> None:
    """Open the window and run the application until the user quits.

    Controls: left drag pans, right drag orbits, the mouse wheel zooms and
    ``R`` resets the view. The "Abrir projeto" button opens a file dialog
    to load another DXF; closing the window quits.

    Furniture: drag a card from the sidebar into the room to place a piece;
    click a piece to select it and drag it to move it; ``Q`` / ``E``
    rotate it and ``Delete`` (or the sidebar button) removes it. Clicking
    another piece selects it; clicking empty space clears the selection.

    The person (yellow circle) is dragged like a piece of furniture; it is
    where the first-person view starts.

    First person ("Primeira pessoa" button, "Voltar" to come back): WASD or
    the arrow keys walk (Shift runs) and the mouse is captured: moving it
    looks around. ``Esc`` frees the mouse (to use the buttons and the
    pipeline panel); clicking the view captures it again. ``Q`` / ``E``
    move the sun 15 minutes back / forward (see ``ui.sun_panel``).

    Sun ("Sol" button or ``S`` in the editor): shows its path over the
    house; drag the sun to change how high it gets and the ball on the
    ring to change the side it comes from.

    The render pipeline runs every frame; until the PBR pass exists its
    image is one G-buffer attachment, and ``G`` shows the next one.
    ``F`` (or its button) shows only the view, on the whole screen, until
    ``Esc`` is pressed.

    ``Tab`` (or its button in the header) hides / shows the side panel.
    """
    pygame.init()
    try:
        context = _open_window(initial_window_size())
        pygame.display.set_caption("Interior Design Simulator")
        renderer = GLRenderer(context)
        # The 2D interface is drawn here, then laid over the 3D view.
        screen = pygame.Surface(_window_size(), pygame.SRCALPHA)
        camera = OrbitCamera()
        editor = FurnitureEditor()
        walker = FirstPersonCamera()
        pipeline = RenderPipeline()
        sun = SunSettings()  # hour, side and inclination
        clock = pygame.time.Clock()

        # --- Application state -------------------------------------------
        current_path = DEFAULT_ROOM_PATH  # file shown in the title area
        error_message = None  # last load error, shown in a red box
        try:
            models, catalog_warnings = load_catalog()
        except CatalogError as error:
            models, catalog_warnings = [], []
            error_message = str(error)
        for warning in catalog_warnings:
            print("Aviso (catálogo): {}".format(warning))
        try:
            presets, preset_warnings = load_light_presets()
        except CatalogError as error:
            presets, preset_warnings = [], []
            error_message = error_message or str(error)
        for warning in preset_warnings:
            print("Aviso (luminárias): {}".format(warning))
        window = MainWindow(Sidebar(models, presets))
        show_warnings = True  # the warnings box can be closed by clicking it
        try:
            room = load_dxf(current_path)
        except (OSError, UnicodeError, RoomInputError) as error:
            room = None  # the window then asks the user to open a file
            error_message = "Não foi possível carregar {}: {}".format(
                current_path.name, error
            )
        else:
            _report_warnings(current_path, room)
        editor.set_room(room)

        running = True
        # "pan" while the left button pans, "furniture" while it drags a
        # piece, "sun" while it drags a handle of the sun, "orbit" while the right one is held, None otherwise.
        drag_mode = None
        # While Q or E is held: (direction, time of the next repeat in ms).
        rotate_hold = None
        # True while walking around in first person, False in the editor.
        first_person = False
        # In first person: True while the mouse is captured (moving it looks
        # around), False after Esc (the cursor is free to click buttons).
        mouse_locked = False
        # Where the captured mouse is kept: the centre of the 3D view.
        mouse_anchor = None

        # --- Main loop: handle events, then redraw ------------------------
        while running:
            # Recomputed every frame because the window can be resized.
            layout = window.layout(screen.get_size(), first_person)
            for event in pygame.event.get():
                # Window resized (different events depending on the platform
                # and Pygame version, so all of them are handled): the
                # interface surface follows the window's new size.
                if event.type in (
                    pygame.VIDEORESIZE,
                    pygame.WINDOWRESIZED,
                    pygame.WINDOWSIZECHANGED,
                    pygame.WINDOWMAXIMIZED,
                    pygame.WINDOWRESTORED,
                ):
                    if screen.get_size() != _window_size():
                        screen = pygame.Surface(_window_size(), pygame.SRCALPHA)
                    layout = window.layout(screen.get_size(), first_person)

                # Quit: window close button.
                elif event.type == pygame.QUIT:
                    running = False

                # Tab: hide / show the side panel (not Alt+Tab).
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                    if not event.mod & pygame.KMOD_ALT and not window.fullscreen:
                        window.toggle_sidebar(screen.get_size())
                        layout = window.layout(screen.get_size(), first_person)

                # R: put the camera back in its initial position.
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    if not first_person:
                        camera.reset()

                # Esc in first person: give the mouse back (click the view
                # to capture it again).
                elif (
                    event.type == pygame.KEYDOWN
                    and event.key == pygame.K_ESCAPE
                    and first_person
                ):
                    if window.fullscreen:  # first leave the full screen
                        _set_fullscreen(window, False)
                    elif mouse_locked:
                        mouse_locked = False
                        _lock_mouse(False, layout.room_area.center)

                # F in first person: full screen, with the mouse captured.
                elif (
                    event.type == pygame.KEYDOWN
                    and event.key == pygame.K_f
                    and first_person
                ):
                    _set_fullscreen(window, not window.fullscreen)
                    mouse_locked = True
                    layout = window.layout(_window_size(), first_person)
                    _lock_mouse(True, layout.room_area.center)

                # G in first person: show the next G-buffer attachment
                # (albedo, normal, position, depth, material).
                elif (
                    event.type == pygame.KEYDOWN
                    and event.key == pygame.K_g
                    and first_person
                ):
                    pipeline.cycle_debug_mode()

                # Q / E released: stop repeating (in the editor and in first person).
                elif event.type == pygame.KEYUP and event.key in _ROTATE_KEYS:
                    if rotate_hold and rotate_hold[0] == _ROTATE_KEYS[event.key]:
                        rotate_hold = None

                # Q / E in first person: 15 minutes back / forward, and keep
                # going while the key is held (see below).
                elif (
                    event.type == pygame.KEYDOWN
                    and event.key in _ROTATE_KEYS
                    and first_person
                ):
                    direction = _ROTATE_KEYS[event.key]
                    sun.step_hour(direction)
                    rotate_hold = (
                        direction,
                        pygame.time.get_ticks() + ROTATE_REPEAT_DELAY,
                    )

                # The keys below only edit furniture: not in first person
                # (WASD / arrows are read every frame instead, see below).
                elif event.type in (pygame.KEYDOWN, pygame.KEYUP) and first_person:
                    pass

                # C: show the walls in front of the camera cut low / full height.
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                    window.cut_walls = not window.cut_walls

                # L: lux map.
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_l:
                    if room is not None:
                        window.lux_map = not window.lux_map

                # S: the sun's path.
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_s:
                    if room is not None:
                        window.sun_gizmo.visible = not window.sun_gizmo.visible

                # Q / E: rotate the selected (or dragged) piece, and keep
                # rotating while the key is held (see below); Delete: remove it.
                elif event.type == pygame.KEYDOWN and event.key in _ROTATE_KEYS:
                    direction = _ROTATE_KEYS[event.key]
                    editor.rotate(direction)
                    rotate_hold = (
                        direction,
                        pygame.time.get_ticks() + ROTATE_REPEAT_DELAY,
                    )
                # The key release is not received if the window loses focus.
                elif event.type == pygame.WINDOWFOCUSLOST:
                    rotate_hold = None
                    if mouse_locked:  # never keep the mouse of another window
                        mouse_locked = False
                        _lock_mouse(False, layout.room_area.center)
                elif event.type == pygame.KEYDOWN and event.key in (
                    pygame.K_DELETE,
                    pygame.K_BACKSPACE,
                ):
                    editor.delete_selected()

                # Mouse captured (first person), left click: switch the light
                # or open / close the door in the centre of the view, if any.
                elif (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                    and mouse_locked
                ):
                    target = _aimed_at(
                        layout.room_area.center, layout.room_area, walker, editor, pipeline
                    )
                    if target is not None:
                        target.toggle()

                # Otherwise its movement is read once per frame (see
                # ``_mouse_look`` below) and its clicks do nothing (the hidden
                # cursor is not pointing at any button).
                elif (
                    event.type
                    in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP)
                    and mouse_locked
                ):
                    pass

                # Left click: message boxes, buttons, or start panning.
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if window.warning_rect and window.warning_rect.collidepoint(
                        event.pos
                    ):
                        show_warnings = False  # clicking the box closes it
                        continue
                    if window.error_rect and window.error_rect.collidepoint(event.pos):
                        error_message = None
                        continue
                    if layout.sidebar_button.collidepoint(event.pos):
                        window.toggle_sidebar(screen.get_size())
                        layout = window.layout(screen.get_size(), first_person)
                        continue
                    if room is not None and layout.view_button.collidepoint(event.pos):
                        # "Primeira pessoa" / "Voltar": switch views.
                        first_person = not first_person
                        layout = window.layout(screen.get_size(), first_person)
                        editor.cancel_drag()
                        drag_mode = None
                        rotate_hold = None
                        if first_person:
                            walker.enter(editor.layout)
                        # The mouse is captured on entering first person
                        # and given back on leaving it.
                        mouse_locked = first_person
                        _lock_mouse(mouse_locked, layout.room_area.center)
                        continue
                    if layout.fullscreen_button.collidepoint(event.pos):
                        _set_fullscreen(window, True)
                        mouse_locked = True
                        layout = window.layout(_window_size(), first_person)
                        _lock_mouse(True, layout.room_area.center)
                        continue
                    if first_person:
                        # A pipeline row switches that pass on / off, "-" / "+"
                        # change a setting; clicking the view captures the mouse.
                        setting_action = window.pipeline_panel.button_at(event.pos)
                        pass_index = window.pipeline_panel.pass_at(event.pos)
                        target = _aimed_at(
                            event.pos, layout.room_area, walker, editor, pipeline
                        )
                        if window.pipeline_panel.all_lights_button_at(event.pos):
                            editor.layout.switch_all_lights()
                        elif setting_action is not None:
                            setting_action()
                        elif pass_index is not None:
                            pipeline.toggle(pass_index)
                        elif target is not None:
                            target.toggle()  # pointed at with the free cursor
                        elif layout.room_area.collidepoint(event.pos):
                            mouse_locked = True
                            _lock_mouse(True, layout.room_area.center)
                        continue
                    if room is not None and layout.lux_button.collidepoint(event.pos):
                        window.lux_map = not window.lux_map  # "Mapa de lux"
                        continue
                    if room is not None and layout.sun_button.collidepoint(event.pos):
                        window.sun_gizmo.visible = not window.sun_gizmo.visible  # "Sol"
                        continue
                    plane_step = window.lux_legend.button_at(event.pos)
                    if plane_step:  # - / + of the legend
                        _move_work_plane(pipeline, plane_step)
                        continue
                    if layout.open_button.collidepoint(event.pos):  # "Abrir projeto"
                        try:
                            selected_path = choose_dxf_file()
                        except FileDialogError as error:
                            error_message = str(error)
                            continue

                        if selected_path is None:
                            continue  # the user cancelled the dialog
                        try:
                            selected_room = load_dxf(selected_path)
                        except (OSError, UnicodeError, RoomInputError) as error:
                            # Keep showing the previous room; only report.
                            error_message = "Não foi possível carregar {}: {}".format(
                                selected_path.name, error
                            )
                        else:
                            room = selected_room
                            current_path = selected_path
                            error_message = None
                            show_warnings = True
                            _report_warnings(current_path, room)
                            editor.set_room(room)
                            camera.reset()
                    elif layout.sidebar.collidepoint(event.pos):
                        adjust = window.sidebar.adjust_button_at(event.pos)
                        if window.sidebar.delete_button_at(event.pos):
                            editor.delete_selected()
                        elif window.sidebar.all_lights_button_at(event.pos):
                            editor.layout.switch_all_lights()
                        elif window.sidebar.switch_at(event.pos):
                            editor.toggle_selected()
                        elif adjust is not None:
                            editor.adjust_selected(*adjust)  # +/- of a light
                        else:
                            model = window.sidebar.model_at(event.pos)
                            preset = window.sidebar.preset_at(event.pos)
                            if model is not None and room is not None:
                                editor.start_new(model)
                                drag_mode = "furniture"
                            elif preset is not None and room is not None:
                                editor.start_new_light(preset)
                                drag_mode = "furniture"
                    elif (
                        room is not None
                        and layout.room_area.collidepoint(event.pos)
                        and window.sun_gizmo.press(event.pos, camera, room, sun)
                    ):
                        drag_mode = "sun"
                    elif (
                        room is not None
                        and layout.room_area.collidepoint(event.pos)
                        and editor.press(event.pos, camera)
                    ):
                        drag_mode = "furniture"  # clicked a piece: move it
                    else:
                        drag_mode = "pan"

                # Right button held: orbit the camera.
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                    if first_person:
                        if layout.room_area.collidepoint(event.pos):
                            mouse_locked = True
                            _lock_mouse(True, layout.room_area.center)
                    elif drag_mode != "furniture":  # never interrupt a piece drag
                        drag_mode = "orbit"
                elif (
                    event.type == pygame.MOUSEBUTTONUP
                    and event.button in (1, 3)
                ):
                    # Releasing the right button does not drop a dragged piece.
                    if drag_mode == "furniture" and event.button == 1:
                        editor.release()
                    window.sun_gizmo.release()
                    if drag_mode != "furniture" or event.button == 1:
                        drag_mode = None

                # Mouse moved while dragging: ``event.rel`` is the movement in
                # pixels since the previous event.
                elif event.type == pygame.MOUSEMOTION and drag_mode:
                    if drag_mode == "furniture":
                        editor.move(event.pos, layout.room_area, camera)
                    elif drag_mode == "sun":
                        window.sun_gizmo.move(event.pos, camera, room, sun)
                    elif drag_mode == "orbit":
                        camera.orbit(*event.rel)
                    else:
                        camera.pan(*event.rel)

                # Wheel: ``event.y`` is +1 per notch up (zoom in), -1 down.
                elif event.type == pygame.MOUSEWHEEL:
                    if first_person:
                        if not mouse_locked and layout.sidebar.collidepoint(
                            pygame.mouse.get_pos()
                        ):
                            window.pipeline_panel.scroll_by(event.y)
                    elif layout.sidebar.collidepoint(pygame.mouse.get_pos()):
                        window.sidebar.scroll_by(event.y)  # scroll the catalogue
                    else:
                        camera.zoom_by(event.y)

            # Captured mouse: look around by as much as it moved, and keep
            # it pinned on the centre of the view.
            if mouse_locked and pygame.key.get_focused():
                if mouse_anchor == layout.room_area.center:
                    _mouse_look(walker, mouse_anchor)
                else:
                    # Just captured, or the view changed size: moving the
                    # mouse to the new centre must not turn the camera.
                    mouse_anchor = layout.room_area.center
                    pygame.mouse.set_pos(mouse_anchor)

            # Q / E held down: one more step each time the interval passes.
            if rotate_hold is not None:
                direction, next_repeat = rotate_hold
                now = pygame.time.get_ticks()
                if now >= next_repeat:
                    if first_person:
                        sun.step_hour(direction)
                    else:
                        editor.rotate(direction)
                    rotate_hold = (direction, now + ROTATE_REPEAT_INTERVAL)

            # First person: walk with the keys held now, for the time the
            # last frame took (capped, so a slow frame is not a big jump),
            # then run the render pipeline.
            image = None  # the pipeline's output, when it gives one
            daylight = None
            if first_person and room is not None and editor.layout is not None:
                pressed = pygame.key.get_pressed()
                forward = right = 0
                for key, (f, r) in _MOVE_KEYS.items():
                    if pressed[key]:
                        forward += f
                        right += r
                running_key = pressed[pygame.K_LSHIFT] or pressed[pygame.K_RSHIFT]
                seconds = min(clock.get_time(), 100) / 1000
                walker.walk(
                    max(-1, min(1, forward)),
                    max(-1, min(1, right)),
                    seconds,
                    running_key,
                    editor.layout,
                )
                editor.layout.doors.update(walker.player, seconds)
                daylight = daylight_for(sun, room)
                image = pipeline.run(
                    Frame(
                        room,
                        editor.layout.items,
                        walker,
                        layout.room_area.size,
                        context,
                        shadow_lights(editor.layout.lights, room),
                        editor.layout.lights,
                        daylight=daylight,
                        doors=editor.layout.doors.openness,
                    )
                )
                if not isinstance(image, moderngl.Texture):
                    image = None

            # First person: the light or door a click would switch now.
            aimed = None
            if first_person and room is not None:
                aimed = _aimed_at(
                    layout.room_area.center if mouse_locked else pygame.mouse.get_pos(),
                    layout.room_area,
                    walker,
                    editor,
                    pipeline,
                )

            # Editor lux map: only the shadow and lux passes run.
            lux = None
            if (
                not first_person
                and window.lux_map
                and room is not None
                and editor.layout is not None
            ):
                lux = update_lux(
                    pipeline,
                    Frame(
                        room,
                        editor.layout.items,
                        walker,
                        layout.room_area.size,
                        context,
                        shadow_lights(editor.layout.lights, room),
                        editor.layout.lights,
                    ),
                )

            # Redraw everything from scratch every frame: the 3D view on the
            # GPU (the pipeline's image, or the preview while it gives
            # none), then the 2D interface over it.
            renderer.begin_frame(screen.get_size(), BACKGROUND_COLOR)
            window.draw_view(
                renderer,
                layout,
                room,
                camera,
                editor,
                walker if first_person else None,
                image,
                lux_pass_of(pipeline) if lux is not None else None,
            )
            window.draw(
                screen,
                room,
                current_path,
                error_message,
                camera,
                editor,
                show_warnings,
                walker if first_person else None,
                pipeline,
                mouse_locked,
                lux,
                sun,
                daylight,
                aimed,
            )
            renderer.draw_overlay(screen)
            pygame.display.flip()  # show the finished frame
            clock.tick(60)  # limit to 60 frames per second
    finally:
        pygame.quit()
