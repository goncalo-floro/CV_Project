"""PBR shading pass (owner: Gonçalo Floro).

Lights every pixel of the G-buffer with ``frame.lights``: glTF
metallic-roughness BRDF (Cook-Torrance), lux from ``rendering.photometry``
(the lux map's), shadows from ``ShadowMapPass``, the lux map's reflected-light
estimate as a diffuse + specular ambient, then exposure,
tone mapping and sRGB. The ground outside is simpler: see ``outdoors`` in
the shader. Returns the image as a ``moderngl.Texture``.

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

from .gpu_scene import GROUND_Z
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
uniform float u_ground_z;       // height of the ground outside
uniform float u_sky_share;      // light on open ground: sky / (sky + sun)

out vec4 frag_color;

// --- The ground outside --------------------------------------------------------

const float GRASS_BRIGHTNESS = 2.2;  // so that sunny grass looks sunny
const float HAZE_M = 55.0;           // where the ground starts to fade into the sky

float hash(vec2 cell) {
    vec3 p = fract(vec3(cell.xyx) * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

// Smooth random values, 0..1, one per unit square.
float noise(vec2 p) {
    vec2 cell = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(cell), hash(cell + vec2(1.0, 0.0)), f.x),
               mix(hash(cell + vec2(0.0, 1.0)), hash(cell + vec2(1.0, 1.0)), f.x), f.y);
}

// 1 = the house does not hide the sun. Its shadow map ends just past the
// house, but a low sun throws the shadow much further: points beyond the
// end are first moved back along the ray, which has the same shadow.
float sun_on_ground(vec3 P, vec3 N) {
    if (u_sun_lx <= 0.0) {
        return 1.0;
    }
    float depth = (u_sun_vp * vec4(P, 1.0)).z;
    float per_metre = -(u_sun_vp * vec4(u_sun_dir, 0.0)).z;
    P += u_sun_dir * max(depth - 0.99, 0.0) / max(per_metre, 1e-6);
    return sun_visibility(P, N, u_sun_dir);
}

// Display-linear colour. The exposure is the one of the rooms, which would
// turn everything outside white, so daylight here is relative to the sky's
// colour (chosen for the screen too). Lamps that shine out through a window
// are added with the normal exposure.
vec3 outdoors(vec3 P, vec3 N, vec3 albedo) {
    float away = distance(P, u_eye);
    // Patches, then blades; the small ones fade out before they flicker.
    float grain = (noise(P.xy * 0.7) - 0.5) * 0.35 * exp(-away / 40.0)
                + (noise(P.xy * 5.0) - 0.5) * 0.35 * exp(-away / 12.0)
                + (noise(P.xy * 23.0) - 0.5) * 0.45 * exp(-away / 4.0);
    albedo *= 1.0 + grain;

    vec3 sky = srgb_to_linear(u_background);
    vec3 light = mix(vec3(dot(sky, vec3(0.2126, 0.7152, 0.0722))), sky, 0.25);
    float share = mix(u_sky_share, 1.0, sun_on_ground(P, N));
    vec3 color = albedo * light * GRASS_BRIGHTNESS * sqrt(share);  // sqrt: the eye adapts

    vec3 lamps = vec3(0.0);
    for (int i = 0; i < MAX_LIGHTS; ++i) {
        if (i >= u_light_count) {
            break;
        }
        // Without a shadow map, or past its range, light goes through walls.
        if (u_is_point[i] == 0 || u_slot[i] < 0) {
            continue;
        }
        float range = u_point_far[u_slot[i]];
        float fade = 1.0 - smoothstep(0.6 * range, 0.95 * range, distance(P, u_pos[i]));
        if (fade > 0.0) {
            lamps += direct_illuminance(i, P, N) * fade * u_light_rgb[i];
        }
    }
    color += tone_map(lamps * albedo / PI);

    float haze = 1.0 - exp(-(away * away) / (HAZE_M * HAZE_M));
    return mix(clamp(color, 0.0, 1.0), sky, haze);
}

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
    if (P.z < u_ground_z + 0.01) {
        frag_color = vec4(to_srgb(outdoors(P, N, albedo)), 1.0);
        return;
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
        _set(program, "u_ground_z", GROUND_Z)
        _set(program, "u_sky_share", float(daylight.sky_share) if daylight else 1.0)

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
