// glTF metallic-roughness material of one surface point, for any fragment
// shader that draws scene geometry (G-buffer and forward passes).
// Uniform names and texture units: rendering/material.py (Material.bind).
// Pasted after "#version" and rendering.shading_glsl.GLSL_SRGB (it uses
// srgb_to_linear); GLSL has no #include.

uniform sampler2D u_base_color_tex;  // sRGB colour + alpha
uniform sampler2D u_mr_tex;          // G = roughness, B = metallic (glTF)
uniform sampler2D u_normal_tex;      // tangent-space normal map
uniform sampler2D u_occlusion_tex;   // R = ambient occlusion

uniform vec4 u_base_color_factor;    // linear
uniform float u_metallic;
uniform float u_roughness;
uniform float u_alpha_cutoff;        // 0 = keep everything (not MASK)
uniform float u_normal_scale;
uniform float u_occlusion_strength;
uniform bool u_has_normal_tex;

// Tangent frame from screen-space derivatives of position and UV, so no
// tangents have to be computed on the CPU ("cotangent frame", C. Schueler).
// Returns false when the UVs do not change across the pixel (no frame).
bool cotangent_frame(vec3 N, vec3 p, vec2 uv, out mat3 tbn) {
    vec3 dp1 = dFdx(p);
    vec3 dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float len2 = max(dot(T, T), dot(B, B));
    if (len2 <= 1e-20) {
        return false;
    }
    float inv = inversesqrt(len2);
    tbn = mat3(T * inv, B * inv, N);
    return true;
}

struct Surface {
    vec4 base;        // linear base colour, a = opacity
    vec3 N;           // world normal, towards the viewer on double-sided faces
    float metallic;
    float roughness;
    float occlusion;
};

// The material at this fragment. Discards it when its alpha is below
// u_alpha_cutoff (glTF alphaMode MASK).
Surface sample_surface(vec3 world_pos, vec3 normal, vec2 uv, vec3 color) {
    Surface s;
    vec4 tex = texture(u_base_color_tex, uv);
    s.base = vec4(srgb_to_linear(tex.rgb), tex.a) * u_base_color_factor
           * vec4(color, 1.0);
    if (s.base.a < u_alpha_cutoff) {
        discard;  // glTF alphaMode MASK
    }

    vec3 N = normalize(normal);
    // Double-sided surfaces seen from behind: the normal faces the viewer.
    if (!gl_FrontFacing) {
        N = -N;
    }
    if (u_has_normal_tex) {
        mat3 tbn;
        if (cotangent_frame(N, world_pos, uv, tbn)) {
            vec3 t = texture(u_normal_tex, uv).xyz * 2.0 - 1.0;
            t.xy *= u_normal_scale;
            N = normalize(tbn * t);
        }
    }
    s.N = N;

    vec4 mr = texture(u_mr_tex, uv);
    s.roughness = clamp(mr.g * u_roughness, 0.0, 1.0);
    s.metallic = clamp(mr.b * u_metallic, 0.0, 1.0);
    s.occlusion = mix(1.0, texture(u_occlusion_tex, uv).r, u_occlusion_strength);
    return s;
}
