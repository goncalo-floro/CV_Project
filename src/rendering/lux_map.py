"""Lux map: illuminance (lux) on the work plane and on every surface,
computed on the GPU (docs/lux/README.md)."""

from dataclasses import dataclass
from math import ceil
from typing import Any, List, Optional, Sequence, Tuple

import moderngl
import numpy as np

from .indirect_light import ambient_lux, room_surfaces
from .photometry import GLSL_DIRECT_LIGHT, is_spot, set_light_uniforms
from .pipeline import RenderPass
from .shadow_pass import ShadowMapPass
from .shadows import glsl_system_library, shadow_key

# Just above the catalogue's table tops (~0.757 m).
WORK_PLANE_M = 0.80
PLANE_LIMITS = (0.0, 1.5, 0.05)  # min, max, step
CELL_M = 0.25
TARGET_LX = 500.0  # EN 12464-1, reading and writing
# First limit: 0 lx (no light).
LUX_BANDS = (0.5, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0)
# Slide 3 from 100 lx; below, black to violet (not the walls' blue).
LUX_COLORS = (
    (0, 0, 0),
    (40, 38, 48),
    (58, 50, 72),
    (80, 62, 104),
    (104, 80, 144),
    (140, 114, 196),
    (126, 180, 166),
    (168, 206, 123),
    (244, 208, 154),
    (232, 151, 48),
    (196, 82, 76),
)
MAX_LIGHTS = 64
PCF_RADIUS = 2

_VERTEX = """
#version 330 core
// Full-screen triangle, no vertex buffer.
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""

_FRAGMENT = """
#version 330 core
const int MAX_LIGHTS = %(max_lights)d;

%(library)s
%(direct_light)s

uniform vec2 u_origin;
uniform float u_cell;
uniform float u_plane;
uniform float u_ambient_lx;

out float lux;

void main() {
    // Pixel centre = cell centre.
    vec3 P = vec3(u_origin + gl_FragCoord.xy * u_cell, u_plane);
    vec3 N = vec3(0.0, 0.0, 1.0);
    float E = u_ambient_lx;
    for (int i = 0; i < MAX_LIGHTS; ++i) {
        if (i >= u_light_count) {
            break;
        }
        E += direct_illuminance(i, P, N);
    }
    lux = E;
}
"""


_SURFACE_VERTEX = """
#version 330 core
uniform mat4 mvp;
uniform mat4 model;
in vec3 in_position;
in vec3 in_normal;
in vec4 in_color;
out vec3 v_world_pos;
out vec3 v_normal;
out float v_alpha;
void main() {
    gl_Position = mvp * vec4(in_position, 1.0);
    v_world_pos = (model * vec4(in_position, 1.0)).xyz;
    v_normal = mat3(model) * in_normal;
    v_alpha = in_color.a;
}
"""

_SURFACE_FRAGMENT = """
#version 330 core
const int MAX_LIGHTS = %(max_lights)d;

%(library)s
%(direct_light)s

uniform vec3 u_toward_camera;
uniform float u_bands[%(bands)d];
uniform vec3 u_band_colors[%(colors)d];
uniform vec3 light;  // shading direction, as in ui.gl_view
uniform vec4 tint;
uniform float u_ambient_lx;
in vec3 v_world_pos;
in vec3 v_normal;
in float v_alpha;
out vec4 f_color;

void main() {
    vec3 N = normalize(v_normal);
    if (dot(N, u_toward_camera) < 0.0) {
        N = -N;  // one-sided panels: the visible side
    }
    float E = u_ambient_lx;
    for (int i = 0; i < MAX_LIGHTS; ++i) {
        if (i >= u_light_count) {
            break;
        }
        E += direct_illuminance(i, v_world_pos, N);
    }
    int band = 0;
    for (int k = 0; k < %(bands)d; ++k) {
        if (E >= u_bands[k]) {
            band = k + 1;
        }
    }
    vec3 color = mix(u_band_colors[band], tint.rgb, tint.a);
    f_color = vec4(color * (0.8 + 0.2 * abs(dot(N, light))), v_alpha);
}
"""


@dataclass
class LuxGrid:
    """``values`` / ``mask`` are (ny, nx), row 0 at the lowest y; ``origin``
    is the corner of cell (0, 0); ``indirect`` is already in ``values``."""

    values: np.ndarray
    mask: np.ndarray
    origin: Tuple[float, float]
    cell: float
    plane_height: float
    unshadowed: int = 0
    indirect: float = 0.0
    reflectance: float = 0.0

    @property
    def shape(self) -> Tuple[int, int]:
        return self.values.shape

    @property
    def inside(self) -> np.ndarray:
        return self.values[self.mask]

    @property
    def average(self) -> float:
        inside = self.inside
        return float(inside.mean()) if inside.size else 0.0

    @property
    def minimum(self) -> float:
        inside = self.inside
        return float(inside.min()) if inside.size else 0.0

    @property
    def maximum(self) -> float:
        inside = self.inside
        return float(inside.max()) if inside.size else 0.0

    @property
    def uniformity(self) -> float:
        """U0 = Emin / Em."""
        average = self.average
        return self.minimum / average if average > 0 else 0.0

    @property
    def share_at_target(self) -> float:
        """Fraction of the cells with at least TARGET_LX."""
        inside = self.inside
        return float((inside >= TARGET_LX).mean()) if inside.size else 0.0


def grid_geometry(room: Any, cell: float = CELL_M) -> Tuple[Tuple[float, float], Tuple[int, int]]:
    """Origin (x, y) and shape (ny, nx) of the grid over the room's bounds."""
    min_x, min_y, max_x, max_y = room.bounds
    nx = max(1, ceil((max_x - min_x) / cell - 1e-9))
    ny = max(1, ceil((max_y - min_y) / cell - 1e-9))
    return (float(min_x), float(min_y)), (ny, nx)


def cell_centres(origin: Tuple[float, float], shape: Tuple[int, int], cell: float) -> np.ndarray:
    """(ny, nx, 2) world (x, y) of every cell's centre."""
    ny, nx = shape
    xs = origin[0] + (np.arange(nx) + 0.5) * cell
    ys = origin[1] + (np.arange(ny) + 0.5) * cell
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.stack((grid_x, grid_y), axis=-1)


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorised ``scene.furniture.point_in_polygon``."""
    x, y = points[..., 0], points[..., 1]
    inside = np.zeros(x.shape, dtype=bool)
    polygon = np.asarray(polygon, dtype=np.float64)
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (crossing_x > x)
    return inside


def grid_mask(
    room: Any, origin: Tuple[float, float], shape: Tuple[int, int], cell: float = CELL_M
) -> np.ndarray:
    """Cells whose centre is inside the outline and outside interior walls."""
    centres = cell_centres(origin, shape, cell)
    mask = points_in_polygon(centres, room.vertex_array)
    for wall in room.interior_walls:
        mask &= ~points_in_polygon(centres, wall.footprint())
    return mask


def lux_key(light: Any) -> tuple:
    """What changes the map (not the colour)."""
    key = shadow_key(light) + (light.flux_lm, getattr(light, "downward", False))
    if is_spot(light):
        key += (light.inner_angle_deg,)
    return key


class LuxMapPass(RenderPass):
    """Keeps ``self.grid`` up to date; hands the previous image on."""

    name = "Lux map"
    implemented = True

    def __init__(self, shadow_pass: ShadowMapPass) -> None:
        super().__init__()
        self.shadow_pass = shadow_pass
        self.plane_height = WORK_PLANE_M
        self.grid: Optional[LuxGrid] = None
        self.computed = 0
        self.ctx: Optional[moderngl.Context] = None
        self.program: Optional[moderngl.Program] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._texture: Optional[moderngl.Texture] = None
        self._framebuffer: Optional[moderngl.Framebuffer] = None
        self._key: Optional[tuple] = None
        self._mask_key: Optional[tuple] = None
        self._mask: Optional[np.ndarray] = None
        self._mask_room: Any = None
        self._surface: Optional[moderngl.Program] = None
        self._lights: List[Any] = []
        self._shadows_on = False
        self._indirect = 0.0

    def run(self, frame: Any, previous: Any) -> Any:
        self.update(frame)
        return previous

    def update(self, frame: Any) -> Optional[LuxGrid]:
        """Recompute if something changed (after the shadow pass)."""
        ctx = getattr(frame, "context", None)
        room = getattr(frame, "room", None)
        if ctx is None or room is None:
            return None
        all_lights = list(getattr(frame, "lights", None) or ())
        lights = all_lights[:MAX_LIGHTS]
        origin, shape = grid_geometry(room)
        mask = self._mask_for(room, origin, shape)

        system, shadows_on, version = None, False, None
        if lights:
            version = self.shadow_pass.scene_for(frame).version
            system = self.shadow_pass.system_for(ctx)
            shadows_on = self.shadow_pass.enabled and len(system.maps) == len(all_lights)

        indirect = ambient_lux(room, all_lights)
        key = (
            id(room),
            version,
            tuple(lux_key(light) for light in lights),
            round(self.plane_height, 4),
            shadows_on,
            round(indirect, 4),
        )
        self._lights, self._shadows_on, self._indirect = lights, shadows_on, indirect
        if self.grid is not None and key == self._key and self._mask_room is room:
            return self.grid

        if lights:
            values = self._render(ctx, lights, system, shadows_on, origin, shape)
            unshadowed = (
                sum(1 for shadow_map in system.maps[: len(lights)] if shadow_map is None)
                if shadows_on
                else len(lights)
            )
        else:
            values = np.zeros(shape, dtype=np.float32)
            unshadowed = 0
        self.grid = LuxGrid(
            values, mask, origin, CELL_M, self.plane_height, unshadowed, indirect,
            room_surfaces(room)[1],
        )
        self._key = key
        return self.grid

    def surface_program(self, ctx: moderngl.Context, toward_camera: Sequence[float]) -> moderngl.Program:
        """Colours each surface by its lux; same inputs as ``gl_view``'s
        solid program."""
        if self._surface is None:
            self._surface = ctx.program(
                vertex_shader=_SURFACE_VERTEX,
                fragment_shader=_SURFACE_FRAGMENT
                % {
                    "max_lights": MAX_LIGHTS,
                    "library": glsl_system_library(),
                    "direct_light": GLSL_DIRECT_LIGHT,
                    "bands": len(LUX_BANDS),
                    "colors": len(LUX_COLORS),
                },
            )
            self._surface["u_bands"].value = LUX_BANDS
            self._surface["u_band_colors"].value = [
                tuple(c / 255.0 for c in color) for color in LUX_COLORS
            ]
        program = self._surface
        system = self.shadow_pass.system_for(ctx)
        system.bind(program, PCF_RADIUS)
        set_light_uniforms(program, self._lights, system if self._shadows_on else None)
        program["u_ambient_lx"].value = self._indirect
        program["u_toward_camera"].value = tuple(float(v) for v in toward_camera)
        return program

    def release(self) -> None:
        for item in (self._vao, self._framebuffer, self._texture, self.program, self._surface):
            if item is not None:
                item.release()
        self._vao = self._framebuffer = self._texture = self.program = self._surface = None
        self._key = None

    def _mask_for(self, room: Any, origin: Tuple[float, float], shape: Tuple[int, int]) -> np.ndarray:
        mask_key = (origin, shape)
        if self._mask is None or self._mask_room is not room or self._mask_key != mask_key:
            self._mask = grid_mask(room, origin, shape)
            self._mask_room, self._mask_key = room, mask_key
            self._key = None
        return self._mask

    def _render(
        self,
        ctx: moderngl.Context,
        lights: Sequence[Any],
        system: Any,
        shadows_on: bool,
        origin: Tuple[float, float],
        shape: Tuple[int, int],
    ) -> np.ndarray:
        ny, nx = shape
        self._prepare(ctx, (nx, ny))
        program = self.program
        # Always bound: every sampler needs a texture.
        system.bind(program, PCF_RADIUS)
        set_light_uniforms(program, lights, system if shadows_on else None)
        program["u_origin"].value = origin
        program["u_cell"].value = CELL_M
        program["u_plane"].value = float(self.plane_height)
        program["u_ambient_lx"].value = self._indirect

        previous_target, previous_viewport = ctx.fbo, ctx.viewport
        self._framebuffer.use()
        ctx.viewport = (0, 0, nx, ny)
        ctx.scissor = None
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        self._vao.render(moderngl.TRIANGLES, vertices=3)
        values = np.frombuffer(self._texture.read(), dtype="f4").reshape(ny, nx).copy()
        if previous_target is not None and not isinstance(
            previous_target.mglo, moderngl.InvalidObject
        ):
            previous_target.use()
            ctx.viewport = previous_viewport
        self.computed += 1
        return values

    def _prepare(self, ctx: moderngl.Context, size: Tuple[int, int]) -> None:
        if self.program is None:
            self.ctx = ctx
            self.program = ctx.program(
                vertex_shader=_VERTEX,
                fragment_shader=_FRAGMENT
                % {
                    "max_lights": MAX_LIGHTS,
                    "library": glsl_system_library(),
                    "direct_light": GLSL_DIRECT_LIGHT,
                },
            )
            self._vao = ctx.vertex_array(self.program, [])
        if self._texture is None or self._texture.size != size:
            for item in (self._framebuffer, self._texture):
                if item is not None:
                    item.release()
            self._texture = ctx.texture(size, 1, dtype="f4")  # lux go past 1.0
            self._framebuffer = ctx.framebuffer(color_attachments=[self._texture])


def lux_pass_of(pipeline: Any) -> Optional[LuxMapPass]:
    """The pipeline's lux pass (``RenderPipeline.lux_pass``; it is not one of
    the first-person ``passes``)."""
    return getattr(pipeline, "lux_pass", None)


def update_lux(pipeline: Any, frame: Any) -> Optional[LuxGrid]:
    """For the editor: run only the shadow pass and the lux pass."""
    passes: List[RenderPass] = list(pipeline.passes)
    lux_pass = lux_pass_of(pipeline)
    if lux_pass is None:
        return None
    for render_pass in passes:
        if isinstance(render_pass, ShadowMapPass) and render_pass.enabled:
            render_pass.run(frame, None)
    return lux_pass.update(frame)
