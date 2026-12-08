"""PBR shading pass (owner: Gonçalo Floro).

Lights every pixel of the G-buffer with ``frame.lights``: glTF
metallic-roughness BRDF (Cook-Torrance), lux from ``rendering.photometry``,
shadows from ``ShadowMapPass``, a diffuse + specular ambient, then exposure,
tone mapping and sRGB. Returns the image as a ``moderngl.Texture``.

Reads the G-buffer of ``GBufferPass`` (``rendering.gbuffer.targets``), or
any object with the same textures (image-sized):

    albedo    rgb = base colour (linear), a = 1 where there is geometry
    normal    xyz = world normal
    material  r = metallic, g = roughness, b = ambient occlusion,
              a = 1 for emissive (light markers; only the sandbox writes it)
    position  xyz = world position

Without them (no G-buffer yet) or without lights, ``previous`` is handed on.
Texture units: 0..3 G-buffer, 8..13 shadow maps.
"""

from typing import Any, List, Optional, Sequence, Tuple

import moderngl

from .photometry import light_params
from .pipeline import PassSetting, RenderPass
from .shadow_pass import ShadowMapPass
from .shadows import glsl_system_library

MAX_LIGHTS = 16
AMBIENT_LX = 6.0
EXPOSURE = 0.12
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

uniform sampler2D u_gb_albedo;
uniform sampler2D u_gb_normal;
uniform sampler2D u_gb_material;
uniform sampler2D u_gb_position;

uniform vec3 u_eye;
uniform float u_ambient_lx;
uniform float u_exposure;
uniform int u_tone_mapping;     // 0 = ACES, 1 = exponential
uniform float u_min_roughness;
uniform vec3 u_background;      // sRGB

uniform int u_light_count;
uniform int u_is_point[MAX_LIGHTS];
uniform int u_slot[MAX_LIGHTS];         // -1 = no shadow
uniform vec3 u_pos[MAX_LIGHTS];
uniform vec3 u_dir[MAX_LIGHTS];
uniform float u_cos_inner[MAX_LIGHTS];
uniform float u_cos_outer[MAX_LIGHTS];
uniform float u_intensity[MAX_LIGHTS];  // candela
uniform vec3 u_light_rgb[MAX_LIGHTS];

out vec4 frag_color;

// --- Cook-Torrance (glTF 2.0, Appendix B) ---------------------------------

// D: GGX normal distribution, alpha = roughness^2.
float distribution_ggx(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// G: Smith / Schlick-GGX masking.
float geometry_smith(float NdotV, float NdotL, float roughness) {
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    float gv = NdotV / (NdotV * (1.0 - k) + k);
    float gl = NdotL / (NdotL * (1.0 - k) + k);
    return gv * gl;
}

// F: Schlick Fresnel.
vec3 fresnel_schlick(float VdotH, vec3 F0) {
    return F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
}

vec3 brdf(vec3 N, vec3 V, vec3 L, vec3 albedo, float metallic, float roughness) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 1e-4);
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float D = distribution_ggx(NdotH, roughness * roughness);
    float G = geometry_smith(NdotV, NdotL, roughness);
    vec3 F = fresnel_schlick(VdotH, F0);

    vec3 specular = D * G * F / (4.0 * NdotV * NdotL);
    vec3 diffuse = (1.0 - F) * (1.0 - metallic) * albedo / PI;
    return diffuse + specular;
}

// --- Ambient ----------------------------------------------------------------

// Radiance of the surrounding room seen in direction D (illuminance / PI).
float environment(vec3 D) {
    return u_ambient_lx / PI * mix(AMBIENT_BELOW, AMBIENT_ABOVE, D.z * 0.5 + 0.5);
}

// Reflected fraction = F0 * x + y (Karis 2014, "Physically Based Shading on Mobile").
vec2 environment_brdf(float roughness, float NdotV) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}

vec3 ambient(vec3 N, vec3 V, vec3 albedo, float metallic, float roughness) {
    float NdotV = max(dot(N, V), 1e-4);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec2 ab = environment_brdf(roughness, NdotV);
    vec3 specular_fraction = F0 * ab.x + ab.y;
    vec3 R = reflect(-V, N);
    vec3 towards = normalize(mix(R, N, roughness * roughness));
    vec3 specular = specular_fraction * environment(towards);
    vec3 diffuse = (1.0 - specular_fraction) * (1.0 - metallic) * albedo * environment(N);
    return diffuse + specular;
}

// --- To the screen ---------------------------------------------------------

// ACES fit by S. Hill (matrices are column-major).
vec3 tone_map_aces(vec3 color) {
    const mat3 to_aces = mat3(
        0.59719, 0.07600, 0.02840,
        0.35458, 0.90834, 0.13383,
        0.04823, 0.01566, 0.83777);
    const mat3 from_aces = mat3(
        1.60475, -0.10208, -0.00327,
        -0.53108, 1.10813, -0.07276,
        -0.07367, -0.00605, 1.07602);
    vec3 v = to_aces * color;
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return clamp(from_aces * (a / b), 0.0, 1.0);
}

vec3 tone_map(vec3 radiance) {
    vec3 exposed = radiance * u_exposure;
    if (u_tone_mapping == 0) {
        return tone_map_aces(exposed);
    }
    return 1.0 - exp(-exposed);
}

vec3 to_srgb(vec3 linear) {
    vec3 low = linear * 12.92;
    vec3 high = 1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055;
    return mix(high, low, vec3(lessThanEqual(linear, vec3(0.0031308))));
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
    float ao = material.b;
    float metallic = clamp(material.r, 0.0, 1.0);
    float roughness = clamp(material.g, u_min_roughness, 1.0);

    vec3 radiance = vec3(0.0);
    for (int i = 0; i < MAX_LIGHTS; ++i) {
        if (i >= u_light_count) {
            break;
        }
        vec3 to_light = u_pos[i] - P;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3 L = to_light * inversesqrt(dist2);
        float NdotL = dot(N, L);
        if (NdotL <= 0.0) {
            continue;
        }
        float E = u_intensity[i] * NdotL / dist2;  // lux
        if (u_is_point[i] == 1) {
            E *= point_visibility(u_slot[i], P, N);
        } else {
            E *= smoothstep(u_cos_outer[i], u_cos_inner[i], dot(-L, u_dir[i]));
            E *= spot_visibility(u_slot[i], P, N);
        }
        if (E <= 0.0) {
            continue;
        }
        radiance += brdf(N, V, L, albedo, metallic, roughness) * E * u_light_rgb[i];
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
        self.ambient_lx = AMBIENT_LX
        self.ctx: Optional[moderngl.Context] = None
        self.program: Optional[moderngl.Program] = None
        self.texture: Optional[moderngl.Texture] = None
        self._framebuffer: Optional[moderngl.Framebuffer] = None
        self._triangle: Optional[moderngl.VertexArray] = None

    def run(self, frame: Any, previous: Any) -> Any:
        ctx = getattr(frame, "context", None)
        lights = list(getattr(frame, "lights", None) or ())[:MAX_LIGHTS]
        if ctx is None or not lights or not is_gbuffer(previous):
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
        self._set_lights(lights, system if shadows_on else None)

        _set(program, "u_eye", tuple(float(v) for v in frame.camera.eye))
        _set(program, "u_ambient_lx", float(self.ambient_lx))
        _set(program, "u_exposure", float(self.exposure))
        _set(program, "u_tone_mapping", TONE_MAPPINGS.index(self.tone_mapping))
        _set(program, "u_min_roughness", MIN_ROUGHNESS)
        _set(program, "u_background", BACKGROUND)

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
                },
            )
            self._triangle = ctx.vertex_array(self.program, [])
        if self.texture is None or self.texture.size != tuple(size):
            for item in (self._framebuffer, self.texture):
                if item is not None:
                    item.release()
            self.texture = ctx.texture(size, 4)
            self._framebuffer = ctx.framebuffer(color_attachments=[self.texture])

    def _set_lights(self, lights: Sequence[Any], system) -> None:
        rows = []
        for index, light in enumerate(lights):
            params = light_params(light)
            slot = system.slot_of(index) if system is not None else -1
            rows.append(
                (
                    int(params.is_point),
                    slot,
                    params.position,
                    params.direction,
                    params.cos_inner,
                    params.cos_outer,
                    params.intensity_cd,
                    params.color,
                )
            )
        _set(self.program, "u_light_count", len(rows))
        names = (
            "u_is_point", "u_slot", "u_pos", "u_dir",
            "u_cos_inner", "u_cos_outer", "u_intensity", "u_light_rgb",
        )
        for column, name in enumerate(names):
            uniform = self.program.get(name, None)
            if uniform is None:
                continue
            values = [row[column] for row in rows]
            values += [values[-1]] * (uniform.array_length - len(values))
            uniform.value = values


def _set(program: moderngl.Program, name: str, value: Any) -> None:
    uniform = program.get(name, None)
    if uniform is not None:
        uniform.value = value
