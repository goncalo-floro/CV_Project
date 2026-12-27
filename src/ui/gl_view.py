"""ModernGL drawing of the room, the furniture and the window's 2D layer.

The GPU does the 3D work that used to be done by hand: the room's faces
(:mod:`ui.room_view`) and the furniture are uploaded once as triangle
meshes, and every frame they are drawn with the camera's matrices and a
depth buffer, so whatever is nearer hides what is behind it, pixel by
pixel. Each frame:

1. the whole window is cleared (:meth:`GLRenderer.begin_frame`);
2. the 3D view is drawn inside its rectangle of the window
   (:meth:`GLRenderer.draw_orbit` in the editor, or
   :meth:`GLRenderer.draw_first_person`), or the render pipeline's image
   if it produced one (:meth:`GLRenderer.draw_texture`);
3. the 2D interface (header, sidebar, buttons, messages), drawn with
   Pygame on a transparent surface, is laid on top as a texture
   (:meth:`GLRenderer.draw_overlay`).

Inside the 3D view the order is: opaque faces, their outline edges and
the lines on the floor, the furniture, then everything translucent (window
glass, glass furniture parts, the person's disc) with depth writes off,
and last the selected piece's box, over everything.

The shading is the same as the old preview: a flat colour per face, lit
by a fixed light with ``0.48 + 0.52 * |n . light|`` (both sides lit
alike). Faces with no normal (glass) are not shaded.

Matrices are kept in the usual maths layout (``M @ p``) in NumPy and
transposed when written to the shaders, which expect column-major data.
"""

from __future__ import annotations

from math import cos, radians, sin, tan
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import moderngl
import numpy as np
import pygame

from .camera import OrbitCamera
from .first_person import FirstPersonCamera
from .room_view import (
    CEILING_COLOR,
    FLOOR_COLOR,
    FLOOR_OUTLINE_COLOR,
    FurnitureView,
    LightView,
    Panel,
    PlayerView,
    RoomGeometry,
    _BOX_EDGES,
    _circle_points,
    room_geometry,
    walls_to_cut,
)

if __package__ and __package__.startswith("src."):
    from ..scene.luminaire_models import LuminairePart, group_matrices, luminaire_parts
else:
    from scene.luminaire_models import LuminairePart, group_matrices, luminaire_parts

if TYPE_CHECKING:
    from src.room_input.models import RoomPlan
    from src.rendering.lux_map import LuxMapPass
    from src.scene.catalog import FurnitureModel


# Direction *towards* the light (from above, slightly to one side).
LIGHT_DIRECTION = (-0.45, -0.55, 0.7)
VIEW_BACKGROUND = (33, 38, 48)  # behind the room (same as the window panel)
PLAYER_ALPHA = 110  # opacity of the person's disc
_LIFT = 0.003  # metres: lines on the floor are drawn this far above it

_SOLID_VERTEX = """
#version 330
uniform mat4 mvp;
uniform mat4 model;
in vec3 in_position;
in vec3 in_normal;
in vec4 in_color;
out vec4 v_color;
out vec3 v_normal;
void main() {
    gl_Position = mvp * vec4(in_position, 1.0);
    v_normal = mat3(model) * in_normal;
    v_color = in_color;
}
"""

_SOLID_FRAGMENT = """
#version 330
uniform vec3 light;
uniform vec4 tint;  // rgb, and how much of it to mix in (0 = none)
in vec4 v_color;
in vec3 v_normal;
out vec4 f_color;
void main() {
    vec3 color = mix(v_color.rgb, tint.rgb, tint.a);
    // A zero normal means "not shaded" (glass).
    float brightness = 1.0;
    if (length(v_normal) > 0.5) {
        brightness = 0.48 + 0.52 * abs(dot(normalize(v_normal), light));
    }
    f_color = vec4(color * brightness, v_color.a);
}
"""

_LINE_VERTEX = """
#version 330
uniform mat4 mvp;
in vec3 in_position;
in vec4 in_color;
out vec4 v_color;
void main() {
    gl_Position = mvp * vec4(in_position, 1.0);
    v_color = in_color;
}
"""

_LINE_FRAGMENT = """
#version 330
in vec4 v_color;
out vec4 f_color;
void main() {
    f_color = v_color;
}
"""

_TEXTURE_VERTEX = """
#version 330
in vec2 in_position;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_position, 0.0, 1.0);
    v_uv = in_uv;
}
"""

_TEXTURE_FRAGMENT = """
#version 330
uniform sampler2D image;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(image, v_uv);
}
"""

_SOLID_FORMAT = ("3f 3f 4f", "in_position", "in_normal", "in_color")
_LINE_FORMAT = ("3f 4f", "in_position", "in_color")
_IDENTITY = np.eye(4)


class _Mesh:
    """Triangles or lines on the GPU (one buffer, one vertex array)."""

    def __init__(
        self,
        ctx: moderngl.Context,
        program: moderngl.Program,
        data: np.ndarray,
        layout: Tuple[str, ...],
        mode: int,
    ) -> None:
        self.ctx = ctx
        self.layout = layout
        self.count = len(data)
        self.mode = mode
        self.buffer = None
        self.array = None
        self._other_arrays: Dict[int, moderngl.VertexArray] = {}
        if self.count:
            self.buffer = ctx.buffer(data.astype("f4").tobytes())
            self.array = ctx.vertex_array(program, [(self.buffer, *layout)])

    def render(self, program: Optional[moderngl.Program] = None) -> None:
        """Draw, optionally with another program with the same attributes."""
        if self.array is None:
            return
        array = self.array
        if program is not None:
            array = self._other_arrays.get(program.glo)
            if array is None:
                array = self.ctx.vertex_array(program, [(self.buffer, *self.layout)])
                self._other_arrays[program.glo] = array
        array.render(self.mode)

    def release(self) -> None:
        if self.array is not None:
            for array in self._other_arrays.values():
                array.release()
            self.array.release()
            self.buffer.release()


class _RoomMeshes:
    """The GPU version of one :class:`RoomGeometry`."""

    def __init__(self, renderer: "GLRenderer", geometry: RoomGeometry) -> None:
        points = np.asarray(geometry.scene.points, dtype=np.float64)
        opaque: List[np.ndarray] = []
        glass: List[np.ndarray] = []
        lines: List[np.ndarray] = []

        panels: List[Panel] = list(geometry.panels)
        for group in geometry.opening_groups:
            panels += group.inner_halves + group.outer_halves
            if group.pane is not None:
                panels.append(group.pane)
        for panel in panels:
            corners = points[panel.corners]
            if panel.alpha is None:
                normal = panel.lit_as or _face_normal(corners)
                opaque.append(_fan(corners, normal, panel.color, 255))
            else:
                glass.append(_fan(corners, (0.0, 0.0, 0.0), panel.color, panel.alpha))
            for first, second in panel.edges:
                lines.append(_line(points[[first, second]], panel.edge_color))

        # Floor and ceiling: possibly concave polygons, so triangulated.
        for ids, color, up in (
            (geometry.floor_ids, FLOOR_COLOR, (0.0, 0.0, 1.0)),
            (geometry.ceiling_ids, CEILING_COLOR, (0.0, 0.0, -1.0)),
        ):
            if len(ids) >= 3:
                polygon = points[ids]
                triangles = polygon[_triangulate(polygon[:, :2])].reshape(-1, 3)
                opaque.append(_vertices(triangles, up, color, 255))

        lift = np.array((0.0, 0.0, _LIFT))
        for ids, color, _ in geometry.floor_lines:
            polyline = points[ids] + lift
            lines.append(_line(_segments(polyline), color))
        outline = points[geometry.outline_ids] + lift
        lines.append(_line(_segments(np.vstack((outline, outline[:1]))), FLOOR_OUTLINE_COLOR))

        ctx = renderer.ctx
        self.opaque = _Mesh(ctx, renderer.solid, _stack(opaque, 10), _SOLID_FORMAT, moderngl.TRIANGLES)
        self.glass = _Mesh(ctx, renderer.solid, _stack(glass, 10), _SOLID_FORMAT, moderngl.TRIANGLES)
        self.lines = _Mesh(ctx, renderer.line, _stack(lines, 7), _LINE_FORMAT, moderngl.LINES)

    def release(self) -> None:
        for mesh in (self.opaque, self.glass, self.lines):
            mesh.release()


class _ModelMeshes:
    """The GPU version of one furniture model (opaque and glass parts)."""

    def __init__(self, renderer: "GLRenderer", model: FurnitureModel) -> None:
        corners = model.vertices[model.faces]  # (M, 3, 3)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(lengths < 1e-12, 1.0, lengths)
        colors = np.hstack(
            (model.face_colors / 255.0, model.face_alpha[:, None] / 255.0)
        )
        data = np.concatenate(
            (
                corners,
                np.repeat(normals[:, None, :], 3, axis=1),
                np.repeat(colors[:, None, :], 3, axis=1),
            ),
            axis=2,
        )  # (M, 3, 10): three vertices per face
        see_through = model.face_alpha < 255
        ctx = renderer.ctx
        self.opaque = _Mesh(
            ctx, renderer.solid, data[~see_through].reshape(-1, 10), _SOLID_FORMAT, moderngl.TRIANGLES
        )
        self.glass = _Mesh(
            ctx, renderer.solid, data[see_through].reshape(-1, 10), _SOLID_FORMAT, moderngl.TRIANGLES
        )

    def release(self) -> None:
        self.opaque.release()
        self.glass.release()


class _LuminaireMesh:
    """The GPU version of one part of a luminaire's model. The parts that
    glow have no normal, so the solid program does not shade them."""

    def __init__(self, renderer: "GLRenderer", part: LuminairePart) -> None:
        self.group = part.group
        self.glow = part.glow
        ids = part.mesh.faces.reshape(-1)
        factor = getattr(part.mesh.material, "baseColorFactor", None)
        linear = np.ones(3) if factor is None else np.asarray(factor[:3], dtype=np.float64) / 255.0
        color = linear ** (1 / 2.2) * 255.0  # glTF factors are linear
        data = _vertices(part.mesh.positions[ids], (0.0, 0.0, 0.0), color, 255)
        if not part.glow:
            data[:, 3:6] = part.mesh.normals[ids]
        self.mesh = _Mesh(renderer.ctx, renderer.solid, data, _SOLID_FORMAT, moderngl.TRIANGLES)


class GLRenderer:
    """Draws the window with ModernGL (see the module docstring).

    Args:
        ctx: The OpenGL context (of the Pygame window, or a standalone
            one for off-screen rendering).
        target: Framebuffer to draw into; the window's by default.
    """

    _CACHE_SIZE = 8  # room meshes kept (both views and a few cut patterns)

    def __init__(self, ctx: moderngl.Context, target: Optional[moderngl.Framebuffer] = None) -> None:
        self.ctx = ctx
        self.target = target if target is not None else ctx.screen
        self.solid = ctx.program(vertex_shader=_SOLID_VERTEX, fragment_shader=_SOLID_FRAGMENT)
        self.line = ctx.program(vertex_shader=_LINE_VERTEX, fragment_shader=_LINE_FRAGMENT)
        self.texture_program = ctx.program(
            vertex_shader=_TEXTURE_VERTEX, fragment_shader=_TEXTURE_FRAGMENT
        )
        light = np.array(LIGHT_DIRECTION)
        self.solid["light"].value = tuple(light / np.linalg.norm(light))
        self.solid["tint"].value = (0.0, 0.0, 0.0, 0.0)
        # A quad covering the whole viewport, for textures.
        quad = np.array(
            [[-1, -1, 0, 0], [1, -1, 1, 0], [-1, 1, 0, 1], [1, 1, 1, 1]], dtype="f4"
        )
        self._quad_buffer = ctx.buffer(quad.tobytes())
        self._quad = ctx.vertex_array(
            self.texture_program, [(self._quad_buffer, "2f 2f", "in_position", "in_uv")]
        )
        self._overlay: Optional[moderngl.Texture] = None
        self._rooms: Dict[int, Tuple[RoomGeometry, _RoomMeshes]] = {}
        self._models: Dict[int, Tuple[FurnitureModel, _ModelMeshes]] = {}
        self._luminaires: Dict[str, List[_LuminaireMesh]] = {}  # model file -> parts
        self._window_size = (1, 1)

    # --- Frame -------------------------------------------------------------

    def begin_frame(self, window_size: Tuple[int, int], color: Tuple[int, int, int]) -> None:
        """Clear the whole window to ``color``."""
        self._window_size = window_size
        self.target.use()
        self.ctx.viewport = (0, 0, *window_size)
        self.ctx.scissor = None
        self.target.clear(*_rgb(color), 1.0, depth=1.0)

    def draw_overlay(self, surface: pygame.Surface) -> None:
        """Lay the Pygame interface (transparent where the 3D view shows)
        over the whole window."""
        size = surface.get_size()
        if self._overlay is None or self._overlay.size != size:
            if self._overlay is not None:
                self._overlay.release()
            self._overlay = self.ctx.texture(size, 4)
            self._overlay.filter = (moderngl.NEAREST, moderngl.NEAREST)
        to_bytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        # Flipped: Pygame rows go down, OpenGL texture rows go up.
        self._overlay.write(to_bytes(surface, "RGBA", True))
        self.ctx.viewport = (0, 0, *size)
        self.ctx.scissor = None
        self._draw_quad(self._overlay)

    def draw_texture(self, texture: moderngl.Texture, area: pygame.Rect) -> None:
        """Show an image (e.g. the render pipeline's output) in ``area``."""
        self._use_area(area, clear=True)
        self._draw_quad(texture)

    # --- 3D views ----------------------------------------------------------

    def draw_orbit(
        self,
        room: RoomPlan,
        area: pygame.Rect,
        camera: OrbitCamera,
        furniture: Sequence[FurnitureView] = (),
        cut_walls: bool = False,
        player: Optional[PlayerView] = None,
        lights: Sequence[LightView] = (),
        lux: Optional[LuxMapPass] = None,
        extra_fit: Sequence[Tuple[float, float, float]] = (),
    ) -> None:
        """The editor's view: orthographic, orbiting around the room.

        ``furniture`` lists the pieces with their highlight style; with
        ``cut_walls`` the walls facing the camera (and the interior walls)
        are drawn :data:`room_view.CUT_WALL_HEIGHT` tall; ``player`` is the
        person's circle on the floor; ``lights`` are the lights' markers;
        ``lux`` colours the surfaces by their lux; ``extra_fit`` are more
        points to keep in view (the sun's path).
        """
        if room.wall_height <= 0 or area.width <= 0 or area.height <= 0:
            return
        cut = walls_to_cut(room, camera) if cut_walls else [False] * len(room.walls)
        geometry = room_geometry(room, tuple(cut), cut_interior=cut_walls)
        # The camera orbits around the centre of the walls' outside corners,
        # at half the wall height, and fits those corners in the view.
        outer = np.asarray(room.outer_vertices)
        (min_x, min_y), (max_x, max_y) = outer.min(axis=0), outer.max(axis=0)
        target = ((min_x + max_x) / 2, (min_y + max_y) / 2, room.wall_height / 2)
        fit_points = geometry.scene.points[: geometry.fit_count]
        if not camera.fit([*fit_points, *extra_fit], target, area):
            return
        view, projection = camera.gl_matrices()
        view_projection = projection @ view

        self._use_area(area, clear=True)
        meshes = self._room_meshes(geometry)
        surface = None
        if lux is not None:
            surface = lux.surface_program(self.ctx, view[2, :3])  # view's +z: towards the camera
            surface["light"].value = self.solid["light"].value
        self._draw_opaque(meshes, view_projection, surface)
        self._draw_furniture(furniture, view_projection, glass=False, program=surface)

        # On the floor, under the furniture: footprints and the person.
        floor_lines = []
        for view_ in furniture:
            if view_.outline_color is not None:
                outline = np.hstack((view_.item.footprint(), np.full((4, 1), _LIFT)))
                floor_lines.append(_line(_segments(np.vstack((outline, outline[:1]))), view_.outline_color))
        if player is not None:
            ring = _circle_points(player.x, player.y, player.radius)
            floor_lines.append(_line(_segments(np.vstack((ring, ring[:1]))), player.color))
            tip = (
                player.x + cos(player.yaw) * player.radius * 1.6,
                player.y + sin(player.yaw) * player.radius * 1.6,
                0.005,
            )
            floor_lines.append(_line(np.array([(player.x, player.y, 0.005), tip]), player.color))
        self._draw_lines(floor_lines, view_projection)
        light_boxes = self._draw_lights(lights, view_projection)

        self._draw_translucent(meshes, furniture, view_projection, player)

        # The selected piece's box last, over everything (no depth test),
        # so it can be seen even behind a wall.
        boxes = []
        for view_ in furniture:
            if view_.box_color is not None:
                corners = np.array(view_.item.box_corners())
                boxes.append(_line(corners[np.array(_BOX_EDGES).ravel()], view_.box_color))
        boxes += light_boxes
        if boxes:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self._draw_lines(boxes, view_projection)

    def draw_first_person(
        self,
        room: RoomPlan,
        area: pygame.Rect,
        camera: FirstPersonCamera,
        furniture: Sequence[FurnitureView] = (),
        lights: Sequence[LightView] = (),
    ) -> None:
        """The view from the eyes of the person: perspective, full-height
        walls and a ceiling."""
        if room.wall_height <= 0 or area.width <= 0 or area.height <= 0:
            return
        projection = camera.projection_matrix(area)
        if projection is None:
            return
        view_projection = projection @ camera.view_matrix()
        geometry = room_geometry(room, (False,) * len(room.walls), ceiling=True)
        self._use_area(area, clear=True)
        meshes = self._room_meshes(geometry)
        self._draw_opaque(meshes, view_projection)
        self._draw_furniture(furniture, view_projection, glass=False)
        self._draw_lights(lights, view_projection)
        self._draw_translucent(meshes, furniture, view_projection, None)

    # --- Helpers -----------------------------------------------------------

    def _use_area(self, area: pygame.Rect, clear: bool) -> None:
        """Draw only inside ``area`` (Pygame coordinates: y goes down)."""
        rect = (area.x, self._window_size[1] - area.bottom, area.width, area.height)
        self.target.use()
        self.ctx.viewport = rect
        self.ctx.scissor = rect
        if clear:
            self.target.clear(*_rgb(VIEW_BACKGROUND), 1.0, depth=1.0, viewport=rect)

    def _draw_opaque(
        self,
        meshes: _RoomMeshes,
        view_projection: np.ndarray,
        program: Optional[moderngl.Program] = None,
    ) -> None:
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        program = program or self.solid
        _set_matrix(program["mvp"], view_projection)
        _set_matrix(program["model"], _IDENTITY)
        program["tint"].value = (0.0, 0.0, 0.0, 0.0)
        # Faces are pushed slightly back so their outlines, which lie
        # exactly on them, always win the depth test.
        ctx.polygon_offset = (1.0, 1.0)
        meshes.opaque.render(program)
        ctx.polygon_offset = (0.0, 0.0)
        _set_matrix(self.line["mvp"], view_projection)
        meshes.lines.render()

    def _draw_lines(self, lines: List[np.ndarray], view_projection: np.ndarray) -> None:
        if not lines:
            return
        mesh = _Mesh(self.ctx, self.line, _stack(lines, 7), _LINE_FORMAT, moderngl.LINES)
        _set_matrix(self.line["mvp"], view_projection)
        mesh.render()
        mesh.release()

    def _draw_lights(
        self, lights: Sequence[LightView], view_projection: np.ndarray
    ) -> List[np.ndarray]:
        """Each light: its 3D model (or, without one, a small unshaded
        diamond in its colour), a line down to what it stands on unless
        the model has a pole, and for a spot the circle its cone's fully
        lit core makes on that surface (inner angle: the outer one often
        reaches past the walls). Returns the selection boxes, drawn later
        on top."""
        if not lights:
            return []
        markers, lines, boxes = [], [], []
        for view in lights:
            light = view.light
            x, y, z = light.position
            base = light.floor_point[2] + _LIFT
            has_model = self._draw_luminaire(view, view_projection)
            if not has_model:
                markers.append(_diamond((x, y, z), view.color))
            if not has_model or light.mount == "ceiling":
                lines.append(_line(np.array([(x, y, z), (x, y, base)]), view.color))
            if light.kind == "spot" and z > base:
                ring = _circle_points(x, y, (z - base) * tan(radians(light.inner_angle_deg)))
                ring[:, 2] = base
                lines.append(_line(_segments(np.vstack((ring, ring[:1]))), view.color))
            if view.box_color is not None:
                corners = np.array(light.box_corners())
                boxes.append(_line(corners[np.array(_BOX_EDGES).ravel()], view.box_color))
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        mesh = _Mesh(self.ctx, self.solid, _stack(markers, 10), _SOLID_FORMAT, moderngl.TRIANGLES)
        _set_matrix(self.solid["mvp"], view_projection)
        _set_matrix(self.solid["model"], _IDENTITY)
        self.solid["tint"].value = (0.0, 0.0, 0.0, 0.0)
        mesh.render()
        mesh.release()
        self._draw_lines(lines, view_projection)
        return boxes

    def _draw_luminaire(self, view: LightView, view_projection: np.ndarray) -> bool:
        """Draw the light's 3D model; returns False if it has none."""
        file = view.light.preset.model
        parts = luminaire_parts(file)
        if not parts:
            return False
        if file not in self._luminaires:
            self._luminaires[file] = [_LuminaireMesh(self, part) for part in parts]
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        matrices = group_matrices(view.light)
        for part in self._luminaires[file]:
            model = matrices[part.group]
            _set_matrix(self.solid["mvp"], view_projection @ model)
            _set_matrix(self.solid["model"], model)
            if view.tint is not None:
                self.solid["tint"].value = (*_rgb(view.tint), 0.65)
            elif part.glow:
                self.solid["tint"].value = (*_rgb(view.color), 0.6 if view.light.on else 0.85)
            else:
                self.solid["tint"].value = (0.0, 0.0, 0.0, 0.0)
            part.mesh.render()
        self.solid["tint"].value = (0.0, 0.0, 0.0, 0.0)
        return True

    def _draw_furniture(
        self,
        furniture: Sequence[FurnitureView],
        view_projection: np.ndarray,
        glass: bool,
        program: Optional[moderngl.Program] = None,
    ) -> None:
        program = program or self.solid
        for view in furniture:
            meshes = self._model_meshes(view.item.model)
            mesh = meshes.glass if glass else meshes.opaque
            if mesh.count == 0:
                continue
            model = _placement(view.item.x, view.item.y, view.item.rotation)
            _set_matrix(program["mvp"], view_projection @ model)
            _set_matrix(program["model"], model)
            if view.tint is not None:
                program["tint"].value = (*_rgb(view.tint), 0.65)
            else:
                program["tint"].value = (0.0, 0.0, 0.0, 0.0)
            mesh.render(program)
        program["tint"].value = (0.0, 0.0, 0.0, 0.0)

    def _draw_translucent(
        self,
        meshes: _RoomMeshes,
        furniture: Sequence[FurnitureView],
        view_projection: np.ndarray,
        player: Optional[PlayerView],
    ) -> None:
        """Glass and the person's disc: blended, tested against the depth
        of the opaque scene but not writing it (so they do not hide each
        other)."""
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.target.depth_mask = False
        _set_matrix(self.solid["mvp"], view_projection)
        _set_matrix(self.solid["model"], _IDENTITY)
        meshes.glass.render()
        self._draw_furniture(furniture, view_projection, glass=True)
        if player is not None:
            ring = _circle_points(player.x, player.y, player.radius)
            centre = np.array([(player.x, player.y, 0.005)])
            fan = np.stack(
                (np.repeat(centre, len(ring), axis=0), ring, np.roll(ring, -1, axis=0)), axis=1
            ).reshape(-1, 3)
            disc = _Mesh(
                ctx,
                self.solid,
                _vertices(fan, (0.0, 0.0, 0.0), player.color, PLAYER_ALPHA),
                _SOLID_FORMAT,
                moderngl.TRIANGLES,
            )
            _set_matrix(self.solid["mvp"], view_projection)
            _set_matrix(self.solid["model"], _IDENTITY)
            disc.render()
            disc.release()
        self.target.depth_mask = True
        ctx.disable(moderngl.BLEND)

    def _draw_quad(self, texture: moderngl.Texture) -> None:
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        texture.use(0)
        self.texture_program["image"].value = 0
        self._quad.render(moderngl.TRIANGLE_STRIP)
        ctx.disable(moderngl.BLEND)

    def _room_meshes(self, geometry: RoomGeometry) -> _RoomMeshes:
        cached = self._rooms.get(id(geometry))
        if cached is not None and cached[0] is geometry:
            return cached[1]
        meshes = _RoomMeshes(self, geometry)
        if len(self._rooms) >= self._CACHE_SIZE:
            oldest_key = next(iter(self._rooms))  # dicts keep insertion order
            self._rooms.pop(oldest_key)[1].release()
        self._rooms[id(geometry)] = (geometry, meshes)
        return meshes

    def _model_meshes(self, model: FurnitureModel) -> _ModelMeshes:
        cached = self._models.get(id(model))
        if cached is not None and cached[0] is model:
            return cached[1]
        meshes = _ModelMeshes(self, model)
        self._models[id(model)] = (model, meshes)
        return meshes


# --- Vertex data -------------------------------------------------------------


def _rgb(color: Sequence[int]) -> Tuple[float, float, float]:
    return color[0] / 255.0, color[1] / 255.0, color[2] / 255.0


def _set_matrix(uniform, matrix: np.ndarray) -> None:
    """Write a maths-layout matrix to a shader (which expects column-major)."""
    uniform.write(np.ascontiguousarray(matrix.T, dtype="f4").tobytes())


def _placement(x: float, y: float, rotation: float) -> np.ndarray:
    """Model matrix of a piece: rotate around Z, then move to ``(x, y)``."""
    c, s = cos(rotation), sin(rotation)
    return np.array(
        [[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )


def _face_normal(corners: np.ndarray) -> Tuple[float, float, float]:
    """Normal of a flat polygon (from the first non-collinear corners)."""
    origin = corners[0]
    for index in range(1, len(corners) - 1):
        normal = np.cross(corners[index] - origin, corners[index + 1] - origin)
        length = np.linalg.norm(normal)
        if length > 1e-12:
            return tuple(normal / length)
    return (0.0, 0.0, 1.0)


def _vertices(
    positions: np.ndarray, normal: Sequence[float], color: Sequence[int], alpha: int
) -> np.ndarray:
    """Rows of ``position, normal, rgba`` (the solid program's format)."""
    count = len(positions)
    rgba = (*_rgb(color), alpha / 255.0)
    return np.hstack(
        (positions, np.tile(normal, (count, 1)), np.tile(rgba, (count, 1)))
    )


def _fan(corners: np.ndarray, normal, color, alpha) -> np.ndarray:
    """Triangles of a convex polygon (a fan from its first corner)."""
    triangles = [
        (corners[0], corners[index], corners[index + 1])
        for index in range(1, len(corners) - 1)
    ]
    return _vertices(np.array(triangles).reshape(-1, 3), normal, color, alpha)


_DIAMOND_SIZE = 0.07  # metres from the centre of a light's marker to a tip


def _diamond(centre: Sequence[float], color: Sequence[int]) -> np.ndarray:
    """Triangles of a small octahedron (a light's marker), unshaded: a
    zero normal tells the solid program not to shade it, so it looks lit."""
    cx, cy, cz = centre
    s = _DIAMOND_SIZE
    tips = [(cx + s, cy, cz), (cx, cy + s, cz), (cx - s, cy, cz), (cx, cy - s, cz)]
    top, bottom = (cx, cy, cz + s), (cx, cy, cz - s)
    triangles = []
    for index in range(4):
        a, b = tips[index], tips[(index + 1) % 4]
        triangles += [a, b, top, b, a, bottom]
    return _vertices(np.array(triangles), (0.0, 0.0, 0.0), color, 255)


def _segments(polyline: np.ndarray) -> np.ndarray:
    """Pairs of points (for ``LINES``) of a polyline."""
    return np.stack((polyline[:-1], polyline[1:]), axis=1).reshape(-1, 3)


def _line(points: np.ndarray, color: Sequence[int]) -> np.ndarray:
    """Rows of ``position, rgba`` (the line program's format)."""
    rgba = (*_rgb(color), 1.0)
    return np.hstack((points, np.tile(rgba, (len(points), 1))))


def _stack(parts: List[np.ndarray], width: int) -> np.ndarray:
    return np.vstack(parts) if parts else np.zeros((0, width))


def _triangulate(polygon: np.ndarray) -> np.ndarray:
    """Ear clipping: ``(T, 3)`` indices of triangles covering a simple polygon.

    A corner is an "ear" when it is convex and no other corner lies inside
    the triangle it makes with its two neighbours; cutting it off leaves a
    smaller simple polygon. Repeating that until three corners are left
    triangulates any simple polygon, convex or not, in O(n^2).
    """
    count = len(polygon)
    x, y = polygon[:, 0], polygon[:, 1]
    area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    sign = 1.0 if area > 0 else -1.0  # counter-clockwise: convex = left turn

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    remaining = list(range(count))
    triangles = []
    guard = 0
    while len(remaining) > 3 and guard < count * count:
        guard += 1
        for position in range(len(remaining)):
            previous = remaining[position - 1]
            current = remaining[position]
            following = remaining[(position + 1) % len(remaining)]
            a, b, c = polygon[previous], polygon[current], polygon[following]
            if sign * cross(a, b, c) <= 1e-12:
                continue  # reflex (or flat) corner: not an ear
            if any(
                sign * cross(a, b, polygon[other]) >= 0
                and sign * cross(b, c, polygon[other]) >= 0
                and sign * cross(c, a, polygon[other]) >= 0
                for other in remaining
                if other not in (previous, current, following)
            ):
                continue  # another corner inside: cutting would overlap
            triangles.append((previous, current, following))
            remaining.pop(position)
            break
        else:
            break  # degenerate polygon: stop rather than loop forever
    if len(remaining) == 3:
        triangles.append(tuple(remaining))
    return np.array(triangles, dtype=np.int64).reshape(-1, 3)
