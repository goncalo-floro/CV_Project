"""PBR shading pass (owner: Gonçalo Floro).

Lights every pixel of the G-buffer with ``frame.lights``: glTF
metallic-roughness BRDF (Cook-Torrance), lux from ``rendering.photometry``
(the lux map's), shadows from ``ShadowMapPass``, the lux map's reflected-light
estimate as a diffuse + specular ambient, then exposure,
tone mapping and sRGB. Returns the image as a ``moderngl.Texture``.

Reads the G-buffer of ``GBufferPass`` (``rendering.gbuffer.targets``), or
any object with the same textures (image-sized):

    albedo    rgb = base colour (linear), a = 1 where there is geometry
    normal    xyz = world normal
    material  r = metallic, g = roughness, b = ambient occlusion,
              a = 1 for emissive (light markers; only the sandbox writes it)
    position  xyz = world position

Without them (no G-buffer yet) or without any luminaire or ``frame.daylight``,
``previous`` is handed on.
Texture units: 0..3 G-buffer, 8..14 shadow maps.
"""

from typing import Any, List, Optional, Tuple

import moderngl

from .indirect_light import ambient_lux
from .photometry import GLSL_DIRECT_LIGHT, set_light_uniforms, set_sun_uniforms
from .pipeline import PassSetting, RenderPass
from .shadow_pass import ShadowMapPass
from .shading_glsl import GLSL_BRDF, GLSL_SRGB, GLSL_TONE_MAP
from .shadows import glsl_system_library

MAX_LIGHTS = 64  # same as the lux map
EV100 = 6.0  # home interior
EXPOSURE = 1.0 / (1.2 * 2.0**EV100)  # physical camera, ISO 100
AMBIENT_LX = 6.0  # without a room (e.g. the sandbox)
NIGHT_LX = 10.0  # least light shown without lamps: just enough to find them
EXPOSURE_STEP = 2 ** 0.5  # half a stop per click
TONE_MAPPINGS = ("ACES", "exponencial")
PCF_RADIUS = 1
BACKGROUND = (0.13, 0.15, 0.19)  # sRGB
MIN_ROUGHNESS = 0.04
# Ambient brighter from above (ceiling) than below (floor); they average to 1.
AMBIENT_ABOVE = 1.3
AMBIENT_BELOW = 0.7

GBUFFER_ATTRIBUTES = ("albedo", "normal", "material", "position")

# Full-screen triangle from gl_VertexID (no vertex buffer).
_VERTEX = """
#version 330 core
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""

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

uniform sampler2D u_gb_albedo;
uniform sampler2D u_gb_normal;
uniform sampler2D u_gb_material;
uniform sampler2D u_gb_position;

uniform vec3 u_eye;
uniform float u_min_roughness;
uniform vec3 u_background;      // sRGB

out vec4 frag_color;

// --- Main --------------------------------------------------------------------

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 albedo_sample = texelFetch(u_gb_albedo, pixel, 0);
    if (albedo_sample.a < 0.5) {
        frag_color = vec4(u_background, 1.0);
        return;
    }
    vec4 material = texelFetch(u_gb_material, pixel, 0);
    vec3 albedo = albedo_sample.rgb;
    if (material.a > 0.5) {
        // Light marker: its own colour, unlit.
        frag_color = vec4(to_srgb(clamp(albedo, 0.0, 1.0)), 1.0);
        return;
    }
    vec3 P = texelFetch(u_gb_position, pixel, 0).xyz;
    vec3 N = normalize(texelFetch(u_gb_normal, pixel, 0).xyz);
    vec3 V = normalize(u_eye - P);
    // Single-sided panels: light the side we see.
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    float ao = material.b;
    float metallic = clamp(material.r, 0.0, 1.0);
    float roughness = clamp(material.g, u_min_roughness, 1.0);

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
    radiance += ambient(N, V, albedo, metallic, roughness) * ao;

    frag_color = vec4(to_srgb(tone_map(radiance)), 1.0);
}
"""


def is_gbuffer(value: Any) -> bool:
    return all(
        isinstance(getattr(value, name, None), moderngl.Texture) for name in GBUFFER_ATTRIBUTES
    )


class PBRShadingPass(RenderPass):
    """Lights the G-buffer; ``exposure`` and ``tone_mapping`` can change at run time."""

    name = "PBR shading"
    implemented = True

    def __init__(self, shadow_pass: ShadowMapPass) -> None:
        super().__init__()
        self.shadow_pass = shadow_pass
        self.exposure = EXPOSURE
        self.tone_mapping = TONE_MAPPINGS[0]
        self.ambient_lx = 0.0  # reflected lux of the last frame
        # Exposure and sun of the last frame, for the transparent pass.
        self.frame_exposure = self.exposure
        self.frame_sun: Optional[Any] = None
        self.ctx: Optional[moderngl.Context] = None
        self.program: Optional[moderngl.Program] = None
        self.texture: Optional[moderngl.Texture] = None
        self._framebuffer: Optional[moderngl.Framebuffer] = None
        self._triangle: Optional[moderngl.VertexArray] = None

    def run(self, frame: Any, previous: Any) -> Any:
        ctx = getattr(frame, "context", None)
        lights = list(getattr(frame, "lights", None) or ())[:MAX_LIGHTS]
        daylight = getattr(frame, "daylight", None)
        # Lights that exist but are all off still give an image: a dark room.
        has_light = lights or daylight or getattr(frame, "luminaires", None)
        if ctx is None or not has_light or not is_gbuffer(previous):
            return previous
        size = previous.normal.size
        self._prepare(ctx, size)
        program = self.program

        for unit, name in enumerate(GBUFFER_ATTRIBUTES):
            getattr(previous, name).use(location=unit)
            program["u_gb_" + name].value = unit

        # Always bind (samplers need a texture); use the slots only if shadows are on.
        system = self.shadow_pass.system_for(ctx)
        system.bind(program, PCF_RADIUS)
        shadows_on = self.shadow_pass.enabled and len(system.maps) == len(lights)
        set_light_uniforms(program, lights, system if shadows_on else None)
        room = getattr(frame, "room", None)
        self.ambient_lx = ambient_lux(room, frame.lights) if room is not None else AMBIENT_LX
        self.frame_exposure = self.exposure
        # Without shadow maps the sun would shine through walls and ceiling.
        self.frame_sun = daylight.sun if daylight and shadows_on else None
        if daylight:
            self.ambient_lx += daylight.indoor_lx
            self.frame_exposure *= daylight.exposure_scale
        if not lights:  # at night, or in a room without windows
            self.ambient_lx = max(self.ambient_lx, NIGHT_LX)
        set_sun_uniforms(program, self.frame_sun)

        _set(program, "u_eye", tuple(float(v) for v in frame.camera.eye))
        _set(program, "u_ambient_lx", float(self.ambient_lx))
        _set(program, "u_exposure", float(self.frame_exposure))
        _set(program, "u_tone_mapping", TONE_MAPPINGS.index(self.tone_mapping))
        _set(program, "u_min_roughness", MIN_ROUGHNESS)
        _set(program, "u_background", daylight.sky_color if daylight else BACKGROUND)

        self._framebuffer.use()
        ctx.viewport = (0, 0, *size)
        ctx.scissor = None
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        self._triangle.render(moderngl.TRIANGLES, vertices=3)
        return self.texture

    def settings(self) -> List[PassSetting]:
        return [
            PassSetting(
                "Exposição",
                lambda: "{:.3f}".format(self.exposure),
                lambda: self._scale_exposure(1 / EXPOSURE_STEP),
                lambda: self._scale_exposure(EXPOSURE_STEP),
            ),
            PassSetting(
                "Tone mapping",
                lambda: self.tone_mapping,
                lambda: self._next_tone_mapping(-1),
                lambda: self._next_tone_mapping(1),
            ),
        ]

    def _scale_exposure(self, factor: float) -> None:
        self.exposure = min(max(self.exposure * factor, 1e-3), 100.0)

    def _next_tone_mapping(self, step: int) -> None:
        index = TONE_MAPPINGS.index(self.tone_mapping)
        self.tone_mapping = TONE_MAPPINGS[(index + step) % len(TONE_MAPPINGS)]

    def release(self) -> None:
        for item in (self._triangle, self._framebuffer, self.texture, self.program):
            if item is not None:
                item.release()
        self._triangle = self._framebuffer = self.texture = self.program = None

    def _prepare(self, ctx: moderngl.Context, size: Tuple[int, int]) -> None:
        if self.program is None:
            self.ctx = ctx
            self.program = ctx.program(
                vertex_shader=_VERTEX,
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
                },
            )
            self._triangle = ctx.vertex_array(self.program, [])
        if self.texture is None or self.texture.size != tuple(size):
            for item in (self._framebuffer, self.texture):
                if item is not None:
                    item.release()
            self.texture = ctx.texture(size, 4)
            self._framebuffer = ctx.framebuffer(color_attachments=[self.texture])


def _set(program: moderngl.Program, name: str, value: Any) -> None:
    uniform = program.get(name, None)
    if uniform is not None:
        uniform.value = value
