"""GLSL shared by the passes that light surfaces (deferred and forward).

Plain strings, pasted into a fragment shader after ``#version`` (GLSL has
no ``#include``), the same way as ``photometry.GLSL_DIRECT_LIGHT``:

``GLSL_SRGB``
    ``srgb_to_linear`` and ``to_srgb`` (exact sRGB curves).
``GLSL_BRDF``
    glTF metallic-roughness BRDF (Cook-Torrance) and the ambient term.
    Declares ``u_ambient_lx``; the shader must define ``PI``,
    ``AMBIENT_ABOVE`` and ``AMBIENT_BELOW`` before it.
``GLSL_TONE_MAP``
    Exposure and tone mapping (ACES or exponential). Declares
    ``u_exposure`` and ``u_tone_mapping`` (0 = ACES, 1 = exponential).
"""

GLSL_SRGB = """
// Exact sRGB -> linear (same curve as gpu_scene._srgb_to_linear).
vec3 srgb_to_linear(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(high, low, vec3(lessThanEqual(c, vec3(0.04045))));
}

vec3 to_srgb(vec3 linear) {
    vec3 low = linear * 12.92;
    vec3 high = 1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055;
    return mix(high, low, vec3(lessThanEqual(linear, vec3(0.0031308))));
}
"""

GLSL_BRDF = """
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

uniform float u_ambient_lx;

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
"""

GLSL_TONE_MAP = """
// --- To the screen ---------------------------------------------------------

uniform float u_exposure;
uniform int u_tone_mapping;     // 0 = ACES, 1 = exponential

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
"""
