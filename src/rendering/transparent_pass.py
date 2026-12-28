"""Transparent surfaces: a forward pass after the deferred shading.

A G-buffer holds one surface per pixel, so see-through surfaces (window
glass, glTF ``alphaMode: BLEND`` parts such as glass tabletops) cannot go
into it. This pass draws them afterwards, straight into the PBR pass's
image:

* lit like the opaque surfaces: same material sampling
  (``gbuffer/shaders/material.glsl``), lights, shadows, BRDF and ambient
  (``rendering.shading_glsl``) as the PBR pass;
* tested against the G-buffer's depth (glass behind a wall is hidden) but
  without writing depth (glass behind glass stays visible);
* blended "over" what is already there, farthest object first
  (:func:`back_to_front`); each object draws its back faces, then its
  front faces.

This is the simple version: each glass fragment is tone-mapped on its own
and blended with the already tone-mapped image (display colours, not light),
so bright highlights on glass are clipped. Blending in HDR before a final
tone-mapping pass is the planned upgrade (.claude/blending-plan.md).

Texture units: 0..3 material (``rendering.material``), 8..10 shadow maps.
"""

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import glm
import moderngl

from .gbuffer import load_shader
from .gbuffer_pass import GBufferPass, mesh_vertex_array
from .gpu_scene import FALLBACK_GLASS_MATERIAL, GpuMesh, GpuScene, column_major
from .material import Material
from .pbr_pass import (
    AMBIENT_ABOVE,
    AMBIENT_BELOW,
    MAX_LIGHTS,
    MIN_ROUGHNESS,
    PCF_RADIUS,
    TONE_MAPPINGS,
    PBRShadingPass,
)
from .photometry import GLSL_DIRECT_LIGHT, set_light_uniforms, set_sun_uniforms
from .pipeline import RenderPass
from .shading_glsl import GLSL_BRDF, GLSL_SRGB, GLSL_TONE_MAP
from .shadow_pass import ShadowMapPass
from .shadows import glsl_system_library

Vec3 = Tuple[float, float, float]

_FRAGMENT = """
#version 330 core
const float PI = 3.14159265;
const int MAX_LIGHTS = %(max_lights)d;
const float AMBIENT_ABOVE = %(ambient_above)f;
const float AMBIENT_BELOW = %(ambient_below)f;

%(library)s
%(direct_light)s
%(srgb)s
%(brdf)s
%(tone_map)s
%(material)s

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;

uniform vec3 u_eye;
uniform float u_min_roughness;

out vec4 frag_color;

void main() {
    Surface s = sample_surface(v_world_pos, v_normal, v_uv, v_color);
    vec3 P = v_world_pos;
    vec3 N = s.N;
    vec3 V = normalize(u_eye - P);
    // Same as the PBR pass: light the side we see.
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    vec3 albedo = s.base.rgb;
    float metallic = s.metallic;
    float roughness = clamp(s.roughness, u_min_roughness, 1.0);

    vec3 radiance = vec3(0.0);
    for (int i = 0; i < MAX_LIGHTS; ++i) {
        if (i >= u_light_count) {
            break;
        }
        float E = direct_illuminance(i, P, N);  // lux, as in the lux map
        if (E <= 0.0) {
            continue;
        }
        vec3 L = normalize(u_pos[i] - P);
        radiance += brdf(N, V, L, albedo, metallic, roughness) * E * u_light_rgb[i];
    }
    float sun_lx = sun_illuminance(P, N);
    if (sun_lx > 0.0) {
        radiance += brdf(N, V, u_sun_dir, albedo, metallic, roughness) * sun_lx * u_sun_rgb;
    }
    radiance += ambient(N, V, albedo, metallic, roughness) * s.occlusion;

    // Display colour, blended over the PBR pass's (already tone-mapped) image.
    frag_color = vec4(to_srgb(tone_map(radiance)), s.base.a);
}
"""


class _Draw(NamedTuple):
    """One transparent mesh to draw: placed by ``model`` (a ``glm.mat4``)."""

    model: Any
    mesh: GpuMesh
    indices: moderngl.Buffer
    material: Material


def back_to_front(draws: Sequence[_Draw], eye: Vec3) -> List[_Draw]:
    """``draws`` sorted farthest first, by the distance from ``eye`` to the
    centre of each mesh's bounding box (in world space)."""

    def distance2(draw: _Draw) -> float:
        center = draw.model * glm.vec4(*draw.mesh.center, 1.0)
        return (
            (center.x - eye[0]) ** 2 + (center.y - eye[1]) ** 2 + (center.z - eye[2]) ** 2
        )

    return sorted(draws, key=distance2, reverse=True)


def transparent_draws(scene: GpuScene) -> List[_Draw]:
    """Every transparent mesh of ``scene``, unsorted.

    Room objects with a BLEND material (window glass); the furniture's
    translucent glTF parts; for furniture shown with its simplified mesh
    (glTF file unreadable), that mesh's glass faces.
    """
    draws: List[_Draw] = []
    for obj in scene.room_objects:
        material = obj.material
        if material is not None and material.is_blend and obj.mesh.glass_indices is not None:
            draws.append(_Draw(obj.model, obj.mesh, obj.mesh.glass_indices, material))
    for obj in scene.furniture_objects:
        parts = scene.transparent_parts(obj.catalog_model)
        if parts is None:
            if obj.mesh.glass_indices is not None:
                draws.append(
                    _Draw(obj.model, obj.mesh, obj.mesh.glass_indices, FALLBACK_GLASS_MATERIAL)
                )
            continue
        for mesh, material in parts:
            draws.append(_Draw(obj.model, mesh, mesh.indices, material))
    return draws


class TransparentPass(RenderPass):
    """Draws the transparent surfaces over the PBR pass's image; returns it.

    Runs only when ``previous`` is the PBR pass's image (otherwise, e.g.
    with the PBR pass off, ``previous`` is handed on unchanged).

    Attributes:
        error: Why the pass could not start (e.g. a shader that does not
            compile), or None. While set, the pass hands ``previous`` on.
    """

    name = "Blending (forward)"
    implemented = True

    def __init__(
        self,
        shadow_pass: ShadowMapPass,
        gbuffer_pass: GBufferPass,
        pbr_pass: PBRShadingPass,
    ) -> None:
        super().__init__()
        self.shadow_pass = shadow_pass
        self.gbuffer_pass = gbuffer_pass
        self.pbr_pass = pbr_pass
        self.ctx: Optional[moderngl.Context] = None
        self.program: Optional[moderngl.Program] = None
        self.error: Optional[str] = None
        self._framebuffer: Optional[moderngl.Framebuffer] = None
        # The textures the framebuffer was made with (they change on resize).
        self._targets: Tuple[Any, Any] = (None, None)
        self._vaos: Dict[Tuple[int, int], moderngl.VertexArray] = {}
        self._scene: Optional[GpuScene] = None  # the scene the VAOs belong to

    def run(self, frame: Any, previous: Any) -> Any:
        ctx = getattr(frame, "context", None)
        pbr, gbuffer_pass = self.pbr_pass, self.gbuffer_pass
        gbuffer = gbuffer_pass.gbuffer
        if (
            ctx is None
            or previous is None
            or previous is not pbr.texture
            or gbuffer is None
            or gbuffer_pass.view_proj is None
            or gbuffer_pass.textures is None
        ):
            return previous
        if self.program is None:
            try:
                self._prepare(ctx)
            except Exception as error:  # noqa: BLE001 - shown in the panel
                self.error = str(error)
                return previous

        scene = self.shadow_pass.scene_for(frame)
        if scene is not self._scene:  # another room: old vertex arrays are stale
            self._release_vaos()
            self._scene = scene
        draws = back_to_front(transparent_draws(scene), tuple(frame.camera.eye))
        if not draws:
            return previous

        program = self.program
        lights = list(getattr(frame, "lights", None) or ())[:MAX_LIGHTS]
        system = self.shadow_pass.system_for(ctx)
        system.bind(program, PCF_RADIUS)
        shadows_on = self.shadow_pass.enabled and len(system.maps) == len(lights)
        set_light_uniforms(program, lights, system if shadows_on else None)
        set_sun_uniforms(program, pbr.frame_sun)
        _set(program, "u_eye", tuple(float(v) for v in frame.camera.eye))
        _set(program, "u_ambient_lx", float(pbr.ambient_lx))
        _set(program, "u_exposure", float(pbr.frame_exposure))
        _set(program, "u_tone_mapping", TONE_MAPPINGS.index(pbr.tone_mapping))
        _set(program, "u_min_roughness", MIN_ROUGHNESS)
        program["u_view_proj"].write(column_major(gbuffer_pass.view_proj))

        framebuffer = self._framebuffer_for(previous, gbuffer.depth)
        framebuffer.use()
        ctx.viewport = (0, 0, *previous.size)
        ctx.scissor = None
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        ctx.front_face = "ccw"
        # "Over" for colour; destination alpha stays 1 (the view blends the
        # image with SRC_ALPHA, so it must stay opaque).
        ctx.blend_func = (
            moderngl.SRC_ALPHA,
            moderngl.ONE_MINUS_SRC_ALPHA,
            moderngl.ZERO,
            moderngl.ONE,
        )
        textures = gbuffer_pass.textures
        for draw in draws:
            program["u_model"].write(draw.model)
            draw.material.bind(program, textures)
            vao = self._vao(draw.mesh, draw.indices)
            # Far side first, then the near side (both only if double-sided).
            faces = ("front", "back") if draw.material.double_sided else ("back",)
            for culled in faces:
                ctx.cull_face = culled
                vao.render(moderngl.TRIANGLES)

        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        ctx.cull_face = "back"
        # Wait for the GPU, so the time the pipeline measures is the real
        # drawing time and not only the time to send the commands.
        ctx.finish()
        return previous

    def release(self) -> None:
        self._release_vaos()
        for item in (self._framebuffer, self.program):
            if item is not None:
                item.release()
        self._framebuffer = self.program = None
        self._targets = (None, None)

    # --- Helpers -------------------------------------------------------------

    def _prepare(self, ctx: moderngl.Context) -> None:
        """Compile the program (first run)."""
        self.ctx = ctx
        self.program = ctx.program(
            vertex_shader=load_shader("gbuffer.vert"),
            fragment_shader=_FRAGMENT
            % {
                "max_lights": MAX_LIGHTS,
                "ambient_above": AMBIENT_ABOVE,
                "ambient_below": AMBIENT_BELOW,
                "library": glsl_system_library(),
                "direct_light": GLSL_DIRECT_LIGHT,
                "srgb": GLSL_SRGB,
                "brdf": GLSL_BRDF,
                "tone_map": GLSL_TONE_MAP,
                "material": load_shader("material.glsl"),
            },
        )
        self.error = None

    def _framebuffer_for(
        self, color: moderngl.Texture, depth: moderngl.Texture
    ) -> moderngl.Framebuffer:
        """Colour = the PBR image, depth = the G-buffer's (read, not written);
        remade when either texture is replaced (window resized)."""
        if self._framebuffer is None or self._targets[0] is not color or self._targets[1] is not depth:
            if self._framebuffer is not None:
                self._framebuffer.release()
            self._framebuffer = self.ctx.framebuffer(
                color_attachments=[color], depth_attachment=depth
            )
            self._framebuffer.depth_mask = False
            self._targets = (color, depth)
        return self._framebuffer

    def _vao(self, mesh: GpuMesh, indices: moderngl.Buffer) -> moderngl.VertexArray:
        key = (id(mesh), id(indices))
        vao = self._vaos.get(key)
        if vao is None:
            vao = mesh_vertex_array(self.ctx, self.program, mesh, indices)
            self._vaos[key] = vao
        return vao

    def _release_vaos(self) -> None:
        for vao in self._vaos.values():
            vao.release()
        self._vaos.clear()


def _set(program: moderngl.Program, name: str, value: Any) -> None:
    uniform = program.get(name, None)
    if uniform is not None:
        uniform.value = value
