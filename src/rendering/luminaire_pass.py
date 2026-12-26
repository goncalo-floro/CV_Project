"""Draws the luminaires' 3D models (``scene.luminaire_models``) into the G-buffer.

Runs after :class:`rendering.gbuffer_pass.GBufferPass`, with its camera and
depth, and hands the same G-buffer on, so the PBR pass lights the models
like everything else. The parts that shine (bulb, lamp shade) are written
as emissive (``material.a = 1``, see ``pbr_pass``) in the light's colour.

The models are not in ``GpuScene``, so they are not in the shadow maps: a
lamp never blocks light.
"""

from typing import Any, Dict, List, Optional, Tuple

import moderngl

from .gbuffer import GBuffer, load_shader
from .gbuffer_pass import GBufferPass, mesh_vertex_array
from .gpu_scene import GpuMesh, _upload_indexed, column_major
from .material import Material
from .pipeline import RenderPass
from .shading_glsl import GLSL_SRGB

if __package__ and __package__.startswith("src."):
    from ..scene.luminaire_models import group_matrices, luminaire_parts
    from ..scene.luminaires import light_color
else:
    from scene.luminaire_models import group_matrices, luminaire_parts
    from scene.luminaires import light_color

GLOW_WHITENESS = 0.7  # a lit lamp looks whiter than the light it gives
GLOW_BOOST = 1.35  # so that a lamp shade is not darker than a well-lit wall

_FRAGMENT = """
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;

uniform vec3 u_eye;
uniform vec3 u_glow;    // linear; black = an ordinary, lit surface

layout(location = 0) out vec4 out_albedo;
layout(location = 1) out vec4 out_normal;
layout(location = 2) out vec4 out_position;
layout(location = 3) out vec4 out_material;

void main() {
    Surface s = sample_surface(v_world_pos, v_normal, v_uv, v_color);
    bool glows = u_glow != vec3(0.0);
    vec3 color = s.base.rgb;
    if (glows) {
        // Darker towards the edges, so that the shape can still be seen.
        float facing = max(dot(s.N, normalize(u_eye - v_world_pos)), 0.0);
        color *= u_glow * mix(0.75, 1.0, facing);
    }
    out_albedo = vec4(color, 1.0);
    out_normal = vec4(s.N, 0.0);
    out_position = vec4(v_world_pos, 1.0);
    out_material = vec4(s.metallic, s.roughness, s.occlusion, glows ? 1.0 : 0.0);
}
"""


class _GpuPart:
    """One part of a model on the GPU."""

    def __init__(self, ctx: moderngl.Context, program: moderngl.Program, part: Any) -> None:
        self.group: str = part.group
        self.glow: float = part.glow
        self.material = Material.from_trimesh(part.mesh.material)
        self.mesh: GpuMesh = _upload_indexed(
            ctx, part.mesh.positions, part.mesh.normals, part.mesh.faces, part.mesh.uvs
        )
        self.vao = mesh_vertex_array(ctx, program, self.mesh, self.mesh.indices)

    def release(self) -> None:
        self.vao.release()
        self.mesh.release()


class LuminairePass(RenderPass):
    """Adds the models of ``frame.luminaires`` to the G-buffer; returns it.

    Attributes:
        error: Why the pass could not start, or None. While set, the pass
            hands ``previous`` on.
    """

    name = "Luminárias (modelos)"
    implemented = True

    def __init__(self, gbuffer_pass: GBufferPass) -> None:
        super().__init__()
        self.gbuffer_pass = gbuffer_pass
        self.program: Optional[moderngl.Program] = None
        self.error: Optional[str] = None
        self._models: Dict[str, List[_GpuPart]] = {}  # model file -> parts

    def run(self, frame: Any, previous: Any) -> Any:
        ctx = getattr(frame, "context", None)
        luminaires = getattr(frame, "luminaires", None) or ()
        view_proj = self.gbuffer_pass.view_proj
        textures = self.gbuffer_pass.textures
        if (
            ctx is None
            or not luminaires
            or not isinstance(previous, GBuffer)
            or view_proj is None
            or textures is None
        ):
            return previous
        if self.program is None:
            try:
                self.program = ctx.program(
                    vertex_shader=load_shader("gbuffer.vert"),
                    fragment_shader="#version 330 core\n"
                    + GLSL_SRGB
                    + load_shader("material.glsl")
                    + _FRAGMENT,
                )
                self.error = None
            except Exception as error:  # noqa: BLE001 - shown in the panel
                self.error = str(error)
                return previous

        program = self.program
        previous.use()
        ctx.scissor = None
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.front_face = "ccw"
        ctx.cull_face = "back"
        program["u_view_proj"].write(column_major(view_proj))
        program["u_eye"].value = tuple(float(v) for v in frame.camera.eye)
        for light in luminaires:
            parts = self._parts(ctx, light.preset.model)
            if not parts:
                continue
            matrices = {name: column_major(m) for name, m in group_matrices(light).items()}
            # Switched off: the bulb and shade are ordinary surfaces.
            color = glow_color(light.kelvin) if light.on else (0.0, 0.0, 0.0)
            for part in parts:
                program["u_model"].write(matrices[part.group])
                program["u_glow"].value = tuple(c * part.glow * GLOW_BOOST for c in color)
                part.material.bind(program, textures)
                part.vao.render(moderngl.TRIANGLES)
        ctx.disable(moderngl.CULL_FACE)
        # Wait for the GPU, so the measured time is the real drawing time.
        ctx.finish()
        return previous

    def release(self) -> None:
        for parts in self._models.values():
            for part in parts:
                part.release()
        self._models.clear()
        if self.program is not None:
            self.program.release()
            self.program = None

    def _parts(self, ctx: moderngl.Context, file: Optional[str]) -> List[_GpuPart]:
        """The model's parts on the GPU, uploaded once and shared by its copies."""
        if not file:
            return []
        if file not in self._models:
            self._models[file] = [
                _GpuPart(ctx, self.program, part) for part in luminaire_parts(file) or ()
            ]
        return self._models[file]


def glow_color(kelvin: float) -> Tuple[float, float, float]:
    """Linear colour of a lit bulb: the light's, closer to white."""
    return tuple(c + (1.0 - c) * GLOW_WHITENESS for c in light_color(kelvin))
