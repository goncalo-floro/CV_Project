"""PBR shading pass of the render pipeline (owner: Gonçalo Floro).

Deferred shading: the G-buffer pass has already drawn the scene once from
the camera and stored, per pixel, *what is there* (position, normal, base
colour, metallic, roughness). This pass draws one full-screen triangle and,
for every pixel, adds up the light of every luminaire with the glTF
metallic-roughness BRDF (Cook-Torrance: GGX, Smith, Schlick), in
photometric units (lux, see ``rendering.photometry``), with the shadow maps
of ``ShadowMapPass``. The light bounced around the room is an ambient term
with a diffuse and a specular part (so smooth metals are not black). The result is a ``moderngl.Texture``: the image the
application shows.

What it reads from ``previous`` (the G-buffer). Any object with these
attributes works (structural typing, like the shadow module's casters):

    albedo    texture: rgb = base colour (LINEAR), a = ambient occlusion
    normal    texture: xyz = world normal (unit), a = 1 where there is
              geometry, 0 for the background
    material  texture: r = metallic, g = roughness, b = 1 for emissive
              pixels (luminaire markers: albedo is then their colour)
    position  texture: xyz = world position (metres, Z up)

All four have the size of the image. When ``previous`` is not such an
object (no G-buffer yet) or there are no lights, the pass hands
``previous`` on unchanged, so the application keeps its preview.

Texture units: 0..3 for the G-buffer; 8..13 belong to the shadow maps.
"""

from typing import Any, Optional, Sequence, Tuple

import moderngl

from .photometry import light_params
from .pipeline import RenderPass
from .shadow_pass import ShadowMapPass
from .shadows import glsl_system_library

MAX_LIGHTS = 16  # same limit as the provisional direct-light pass
AMBIENT_LX = 6.0  # light bounced around the room, as a constant
EXPOSURE = 0.12  # camera exposure for the tone mapping
PCF_RADIUS = 1  # 3x3 soft shadow edges
BACKGROUND = (0.13, 0.15, 0.19)  # sRGB, where the G-buffer has no geometry
MIN_ROUGHNESS = 0.04  # roughness 0 would make an infinitely thin highlight
# The ambient environment is brighter above (lit ceiling and walls) than
# below (floor); the two average to 1, so AMBIENT_LX stays the illuminance.
AMBIENT_ABOVE = 1.3
AMBIENT_BELOW = 0.7

GBUFFER_ATTRIBUTES = ("albedo", "normal", "material", "position")

# One triangle that covers the whole screen, made from gl_VertexID alone
# (no vertex buffer): corners (-1,-1), (3,-1), (-1,3).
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
const float AMBIENT_ABOVE = %(ambient_above)f;  // relative brightness of the
const float AMBIENT_BELOW = %(ambient_below)f;  // environment above / below

%(library)s

uniform sampler2D u_gb_albedo;
uniform sampler2D u_gb_normal;
uniform sampler2D u_gb_material;
uniform sampler2D u_gb_position;

uniform vec3 u_eye;
uniform float u_ambient_lx;
uniform float u_exposure;
uniform float u_min_roughness;
uniform vec3 u_background;      // sRGB

uniform int u_light_count;
uniform int u_is_point[MAX_LIGHTS];
uniform int u_slot[MAX_LIGHTS];         // ShadowSystem.slot_of(i), -1 = no shadow
uniform vec3 u_pos[MAX_LIGHTS];
uniform vec3 u_dir[MAX_LIGHTS];
uniform float u_cos_inner[MAX_LIGHTS];
uniform float u_cos_outer[MAX_LIGHTS];
uniform float u_intensity[MAX_LIGHTS];  // candela
uniform vec3 u_light_rgb[MAX_LIGHTS];   // colour of the light (Kelvin), linear

out vec4 frag_color;

// --- Cook-Torrance terms (glTF 2.0, Appendix B) ------------------------------

// D: how many microfacets face H (GGX / Trowbridge-Reitz). alpha = roughness^2.
float distribution_ggx(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// G: microfacets hiding each other at grazing angles (Smith, Schlick-GGX,
// k for direct light).
float geometry_smith(float NdotV, float NdotL, float roughness) {
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    float gv = NdotV / (NdotV * (1.0 - k) + k);
    float gl = NdotL / (NdotL * (1.0 - k) + k);
    return gv * gl;
}

// F: more reflection at grazing angles (Schlick).
vec3 fresnel_schlick(float VdotH, vec3 F0) {
    return F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
}

// Light reflected towards V per lux arriving from L (units: 1/sr).
vec3 brdf(vec3 N, vec3 V, vec3 L, vec3 albedo, float metallic, float roughness) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 1e-4);
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);  // dielectrics reflect 4%%
    float D = distribution_ggx(NdotH, roughness * roughness);
    float G = geometry_smith(NdotV, NdotL, roughness);
    vec3 F = fresnel_schlick(VdotH, F0);

    vec3 specular = D * G * F / (4.0 * NdotV * NdotL);
    // What the surface reflected (F) does not enter it; metals have no diffuse.
    vec3 diffuse = (1.0 - F) * (1.0 - metallic) * albedo / PI;
    return diffuse + specular;
}

// --- Ambient (light bounced around the room) ---------------------------------
//
// The room around every point is treated as a big, soft environment whose
// radiance is u_ambient_lx / PI (a uniform environment of radiance Le gives
// an illuminance of PI * Le), a bit brighter from above (lit ceiling and
// walls) than from below (floor, furniture).

// Environment radiance seen in direction D.
float environment(vec3 D) {
    return u_ambient_lx / PI * mix(AMBIENT_BELOW, AMBIENT_ABOVE, D.z * 0.5 + 0.5);
}

// Pre-integrated specular BRDF for an environment light: returns (scale, bias)
// so that the reflected fraction is F0 * scale + bias (B. Karis, "Physically
// Based Shading on Mobile", 2014: an analytic fit of the split-sum table).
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
    // Smooth surfaces reflect what is in the mirror direction; rough ones
    // see the environment from all around (towards the normal).
    vec3 R = reflect(-V, N);
    vec3 towards = normalize(mix(R, N, roughness * roughness));
    vec3 specular = specular_fraction * environment(towards);
    // What was reflected does not enter the surface; metals have no diffuse.
    vec3 diffuse = (1.0 - specular_fraction) * (1.0 - metallic) * albedo * environment(N);
    return diffuse + specular;
}

// --- Main --------------------------------------------------------------------

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 normal_sample = texelFetch(u_gb_normal, pixel, 0);
    if (normal_sample.a < 0.5) {
        frag_color = vec4(u_background, 1.0);  // nothing drawn here
        return;
    }
    vec4 albedo_sample = texelFetch(u_gb_albedo, pixel, 0);
    vec4 material = texelFetch(u_gb_material, pixel, 0);
    vec3 albedo = albedo_sample.rgb;
    if (material.b > 0.5) {
        // A luminaire's marker: its own colour, not lit, straight to sRGB.
        frag_color = vec4(pow(albedo, vec3(1.0 / 2.2)), 1.0);
        return;
    }
    vec3 P = texelFetch(u_gb_position, pixel, 0).xyz;
    vec3 N = normalize(normal_sample.xyz);
    vec3 V = normalize(u_eye - P);
    // Thin panels have one face only: light them from the side we see.
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    float ao = albedo_sample.a;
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
            continue;  // the light is behind the surface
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

    vec3 mapped = 1.0 - exp(-radiance * u_exposure);           // tone mapping
    frag_color = vec4(pow(mapped, vec3(1.0 / 2.2)), 1.0);       // to sRGB
}
"""


def is_gbuffer(value: Any) -> bool:
    """Whether ``value`` has the four G-buffer textures this pass reads."""
    return all(
        isinstance(getattr(value, name, None), moderngl.Texture) for name in GBUFFER_ATTRIBUTES
    )


class PBRShadingPass(RenderPass):
    """Lights the G-buffer with ``frame.lights`` (metallic-roughness PBR).

    Attributes:
        exposure: Multiplies the radiance before the tone mapping (can be
            changed at run time).
        ambient_lx: The constant bounced light, in lux.
        texture: The last image (RGBA8, sRGB), or None.
    """

    name = "PBR shading"
    implemented = True

    def __init__(self, shadow_pass: ShadowMapPass) -> None:
        super().__init__()
        self.shadow_pass = shadow_pass
        self.exposure = EXPOSURE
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
            return previous  # no G-buffer yet, or nothing to light
        size = previous.normal.size
        self._prepare(ctx, size)
        program = self.program

        for unit, name in enumerate(GBUFFER_ATTRIBUTES):
            getattr(previous, name).use(location=unit)
            program["u_gb_" + name].value = unit

        # Shadows: always bind (every sampler needs a valid texture), but use
        # the slots only while the shadow pass is on and up to date.
        system = self.shadow_pass.system_for(ctx)
        system.bind(program, PCF_RADIUS)
        shadows_on = self.shadow_pass.enabled and len(system.maps) == len(lights)
        self._set_lights(lights, system if shadows_on else None)

        _set(program, "u_eye", tuple(float(v) for v in frame.camera.eye))
        _set(program, "u_ambient_lx", float(self.ambient_lx))
        _set(program, "u_exposure", float(self.exposure))
        _set(program, "u_min_roughness", MIN_ROUGHNESS)
        _set(program, "u_background", BACKGROUND)

        self._framebuffer.use()
        ctx.viewport = (0, 0, *size)
        ctx.scissor = None
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        self._triangle.render(moderngl.TRIANGLES, vertices=3)
        return self.texture

    def release(self) -> None:
        for item in (self._triangle, self._framebuffer, self.texture, self.program):
            if item is not None:
                item.release()
        self._triangle = self._framebuffer = self.texture = self.program = None

    # --- Helpers -------------------------------------------------------------

    def _prepare(self, ctx: moderngl.Context, size: Tuple[int, int]) -> None:
        """Compile the program once; (re)create the image when the size changes."""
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
        """Every light as uniform arrays (see ``rendering.photometry``)."""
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
                continue  # the compiler removed it (unused)
            values = [row[column] for row in rows]
            values += [values[-1]] * (uniform.array_length - len(values))  # pad
            uniform.value = values


def _set(program: moderngl.Program, name: str, value: Any) -> None:
    """Set a uniform if the compiler kept it."""
    uniform = program.get(name, None)
    if uniform is not None:
        uniform.value = value
