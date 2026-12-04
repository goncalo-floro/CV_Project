"""Provisional image of the pipeline: direct light of the luminaires, with
their shadows, until the G-buffer and PBR passes exist.

It only draws when no earlier pass produced an image (``previous`` is not a
texture) and the frame has lights; otherwise it hands ``previous`` on, so
the application keeps its own preview. Once the PBR pass returns an image,
this pass steps aside by itself and can be deleted.

Each luminaire is drawn as a small glowing cube in its colour, so it can
be seen in the image.

Shading: Lambert diffuse in photometric units (lux), the same as the shadow
sandbox. The shadow visibility multiplies the direct light only; a constant
ambient term stands for the light bounced around the room.
"""

from math import cos, pi, radians
from typing import Any, Dict, Optional, Sequence, Tuple

import glm
import moderngl
import numpy as np

from .gpu_scene import GpuMesh, QuadBuilder, SceneObject
from .pipeline import RenderPass
from .shadow_pass import ShadowMapPass
from .shadows import glsl_system_library

if __package__ and __package__.startswith("src."):
    from ..scene.luminaires import light_color
else:
    from scene.luminaires import light_color

MAX_LIGHTS = 16  # luminaires lit by this pass (the first ones in frame.lights)
MARKER_HALF = 0.04  # metres: half the size of a luminaire's glowing cube
AMBIENT_LX = 6.0
EXPOSURE = 0.12
PCF_RADIUS = 1  # 3x3 (docs/sombras/03_etapa3.md)
BACKGROUND = (0.13, 0.15, 0.19)

_VERTEX = """
#version 330 core
in vec3 in_position;
in vec3 in_normal;
in vec3 in_color;
uniform mat4 u_model;
uniform mat4 u_view_proj;
out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_color;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world_pos = world.xyz;
    v_normal = mat3(transpose(inverse(u_model))) * in_normal;
    v_color = in_color;
    gl_Position = u_view_proj * world;
}
"""

_FRAGMENT = """
#version 330 core
const float PI = 3.14159265;
const int MAX_LIGHTS = %(max_lights)d;

%(library)s

in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_color;

uniform vec3 u_eye;
uniform float u_alpha;          // 1 opaque, < 1 glass
uniform vec3 u_emissive;        // not black: a luminaire's marker, not lit
uniform float u_ambient_lx;
uniform float u_exposure;
uniform int u_light_count;
uniform int u_is_point[MAX_LIGHTS];
uniform int u_slot[MAX_LIGHTS];         // ShadowSystem.slot_of(i), -1 = no shadow
uniform vec3 u_pos[MAX_LIGHTS];
uniform vec3 u_dir[MAX_LIGHTS];
uniform float u_cos_inner[MAX_LIGHTS];
uniform float u_cos_outer[MAX_LIGHTS];
uniform float u_intensity[MAX_LIGHTS];  // candela
uniform vec3 u_light_rgb[MAX_LIGHTS];   // colour of the light (Kelvin)

out vec4 frag_color;

void main() {
    if (u_emissive != vec3(0.0)) {
        frag_color = vec4(u_emissive, 1.0);
        return;
    }
    vec3 N = normalize(v_normal);
    // Lit from both sides: the catalogue's thin panels have one face only.
    if (dot(N, u_eye - v_world_pos) < 0.0) {
        N = -N;
    }
    vec3 lit = vec3(0.0);
    for (int i = 0; i < MAX_LIGHTS; ++i) {
        if (i >= u_light_count) {
            break;
        }
        vec3 to_light = u_pos[i] - v_world_pos;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3 L = to_light * inversesqrt(dist2);
        float E = u_intensity[i] * max(dot(N, L), 0.0) / dist2;   // lux
        if (u_is_point[i] == 1) {
            E *= point_visibility(u_slot[i], v_world_pos, N);
        } else {
            E *= smoothstep(u_cos_outer[i], u_cos_inner[i], dot(-L, u_dir[i]));
            E *= spot_visibility(u_slot[i], v_world_pos, N);
        }
        lit += E * u_light_rgb[i];
    }
    vec3 radiance = v_color / PI * (lit + u_ambient_lx);
    vec3 mapped = 1.0 - exp(-radiance * u_exposure);       // simple tone mapping
    frag_color = vec4(pow(mapped, vec3(1.0 / 2.2)), u_alpha);  // to sRGB
}
"""


class _Area:
    """Width and height, as ``FirstPersonCamera.projection_matrix`` expects
    from a ``pygame.Rect`` (so this module does not need pygame)."""

    def __init__(self, size: Tuple[int, int]) -> None:
        self.width, self.height = size


class DirectLightPreviewPass(RenderPass):
    """Draws the room lit by ``frame.lights``, with the shadows of
    ``shadow_pass``, into a texture (the pipeline's image)."""

    name = "Luz direta (provisória)"
    implemented = True

    def __init__(self, shadow_pass: ShadowMapPass) -> None:
        super().__init__()
        self.shadow_pass = shadow_pass
        self.ctx: Optional[moderngl.Context] = None
        self.program: Optional[moderngl.Program] = None
        self.texture: Optional[moderngl.Texture] = None
        self._depth: Optional[moderngl.Renderbuffer] = None
        self._framebuffer: Optional[moderngl.Framebuffer] = None
        self._vaos: Dict[Tuple[int, int], moderngl.VertexArray] = {}
        self._marker: Optional[GpuMesh] = None

    def run(self, frame: Any, previous: Any) -> Any:
        ctx = getattr(frame, "context", None)
        lights = list(getattr(frame, "lights", None) or ())[:MAX_LIGHTS]
        if ctx is None or not lights or isinstance(previous, moderngl.Texture):
            return previous  # nothing to light, or a real pass already drew
        width, height = frame.size
        if width <= 0 or height <= 0:
            return previous
        self._prepare(ctx, (width, height))
        scene = self.shadow_pass.scene_for(frame)
        program = self.program

        # Shadows: always bind (every sampler needs a valid texture), but
        # use the slots only while the shadow pass is on.
        system = self.shadow_pass.system_for(ctx)
        system.bind(program, PCF_RADIUS)
        shadows_on = self.shadow_pass.enabled and len(system.maps) == len(lights)
        self._set_lights(lights, system if shadows_on else None)

        camera = frame.camera
        projection = camera.projection_matrix(_Area((width, height)))
        view_projection = projection @ camera.view_matrix()
        program["u_view_proj"].write(_column_major(view_projection))
        program["u_eye"].value = tuple(float(v) for v in camera.eye)
        program["u_ambient_lx"].value = AMBIENT_LX
        program["u_exposure"].value = EXPOSURE

        self._framebuffer.use()
        ctx.viewport = (0, 0, width, height)
        ctx.scissor = None
        self._framebuffer.clear(*BACKGROUND, 1.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)

        program["u_alpha"].value = 1.0
        program["u_emissive"].value = (0.0, 0.0, 0.0)
        for obj in scene.objects:
            self._draw(obj, obj.mesh.shadow_indices)
        self._draw_markers(lights)
        # Glass last, blended, without hiding what is behind it.
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._framebuffer.depth_mask = False
        program["u_alpha"].value = 0.3
        for obj in scene.objects:
            self._draw(obj, obj.mesh.glass_indices)
        self._framebuffer.depth_mask = True
        ctx.disable(moderngl.BLEND)
        return self.texture

    def release(self) -> None:
        for vao in self._vaos.values():
            vao.release()
        self._vaos.clear()
        if self._marker is not None:
            self._marker.release()
            self._marker = None
        for item in (self._framebuffer, self.texture, self._depth, self.program):
            if item is not None:
                item.release()
        self._framebuffer = self.texture = self._depth = self.program = None

    # --- Helpers -------------------------------------------------------------

    def _prepare(self, ctx: moderngl.Context, size: Tuple[int, int]) -> None:
        """Compile the program once; (re)create the image when the size changes."""
        if self.program is None:
            self.ctx = ctx
            self.program = ctx.program(
                vertex_shader=_VERTEX,
                fragment_shader=_FRAGMENT
                % {"max_lights": MAX_LIGHTS, "library": glsl_system_library()},
            )
        if self.texture is None or self.texture.size != size:
            for item in (self._framebuffer, self.texture, self._depth):
                if item is not None:
                    item.release()
            self.texture = ctx.texture(size, 4)
            self._depth = ctx.depth_renderbuffer(size)
            self._framebuffer = ctx.framebuffer(
                color_attachments=[self.texture], depth_attachment=self._depth
            )

    def _set_lights(self, lights: Sequence[Any], system) -> None:
        program = self.program
        rows = []
        for index, light in enumerate(lights):
            if hasattr(light, "direction"):
                outer = cos(radians(light.outer_angle_deg))
                inner = cos(radians(light.inner_angle_deg))
                direction = np.asarray(tuple(light.direction), dtype=np.float64)
                direction /= max(np.linalg.norm(direction), 1e-12)
                # Uniform cone: I = flux / (2 pi (1 - cos outer)).
                intensity = light.flux_lm / (2 * pi * (1 - outer))
                is_point = 0
            else:
                outer, inner, direction = -1.0, -1.0, np.array((0.0, 0.0, -1.0))
                intensity = light.flux_lm / (4 * pi)  # I = flux / (4 pi)
                is_point = 1
            slot = system.slot_of(index) if system is not None else -1
            rows.append(
                (
                    is_point,
                    slot,
                    tuple(float(v) for v in light.position),
                    tuple(float(v) for v in direction),
                    inner,
                    outer,
                    intensity,
                    light_color(light.kelvin),
                )
            )
        program["u_light_count"].value = len(rows)
        names = (
            "u_is_point", "u_slot", "u_pos", "u_dir",
            "u_cos_inner", "u_cos_outer", "u_intensity", "u_light_rgb",
        )
        for column, name in enumerate(names):
            uniform = program.get(name, None)
            if uniform is None:
                continue
            values = [row[column] for row in rows]
            values += [values[-1]] * (uniform.array_length - len(values))  # pad
            uniform.value = values

    def _draw_markers(self, lights: Sequence[Any]) -> None:
        """A small glowing cube at every luminaire, in its colour."""
        if self._marker is None:
            builder = QuadBuilder()
            builder.box((-MARKER_HALF,) * 3, (MARKER_HALF,) * 3)
            self._marker = builder.upload(self.ctx, (1.0, 1.0, 1.0))
        for light in lights:
            glow = tuple(c ** (1 / 2.2) for c in light_color(light.kelvin))  # to sRGB
            self.program["u_emissive"].value = glow
            marker = SceneObject("luminaire", self._marker, glm.translate(glm.vec3(light.position)))
            self._draw(marker, self._marker.shadow_indices)
        self.program["u_emissive"].value = (0.0, 0.0, 0.0)

    def _draw(self, obj, indices: Optional[moderngl.Buffer]) -> None:
        if indices is None:
            return
        mesh: GpuMesh = obj.mesh
        key = (id(mesh), id(indices))
        vao = self._vaos.get(key)
        if vao is None:
            vao = self.ctx.vertex_array(
                self.program,
                [
                    (mesh.positions, "3f", "in_position"),
                    (mesh.normals, "3f", "in_normal"),
                    (mesh.colors, "3f", "in_color"),
                ],
                index_buffer=indices,
                index_element_size=4,
            )
            self._vaos[key] = vao
        self.program["u_model"].write(obj.model)
        vao.render(moderngl.TRIANGLES)


def _column_major(matrix: np.ndarray) -> bytes:
    """A maths-layout NumPy matrix (``M @ p``) as GLSL expects it."""
    return np.ascontiguousarray(matrix.T, dtype="f4").tobytes()
