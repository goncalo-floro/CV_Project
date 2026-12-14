#version 330 core
// G-buffer pass, fragment stage: store what the lighting needs, per pixel.
// Outputs follow rendering/gbuffer/targets.py (ATTACHMENTS).
// Uniform names and texture units: rendering/material.py (Material.bind).

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;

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

layout(location = 0) out vec4 out_albedo;
layout(location = 1) out vec4 out_normal;
layout(location = 2) out vec4 out_position;
layout(location = 3) out vec4 out_material;

// Exact sRGB -> linear (same curve as gpu_scene._srgb_to_linear).
vec3 srgb_to_linear(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(high, low, vec3(lessThanEqual(c, vec3(0.04045))));
}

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

void main() {
    vec4 tex = texture(u_base_color_tex, v_uv);
    vec4 base = vec4(srgb_to_linear(tex.rgb), tex.a) * u_base_color_factor
              * vec4(v_color, 1.0);
    if (base.a < u_alpha_cutoff) {
        discard;  // glTF alphaMode MASK
    }

    vec3 N = normalize(v_normal);
    // Double-sided surfaces seen from behind: the normal faces the viewer.
    if (!gl_FrontFacing) {
        N = -N;
    }
    if (u_has_normal_tex) {
        mat3 tbn;
        if (cotangent_frame(N, v_world_pos, v_uv, tbn)) {
            vec3 t = texture(u_normal_tex, v_uv).xyz * 2.0 - 1.0;
            t.xy *= u_normal_scale;
            N = normalize(tbn * t);
        }
    }

    vec4 mr = texture(u_mr_tex, v_uv);
    float roughness = clamp(mr.g * u_roughness, 0.0, 1.0);
    float metallic = clamp(mr.b * u_metallic, 0.0, 1.0);
    float occlusion = mix(1.0, texture(u_occlusion_tex, v_uv).r, u_occlusion_strength);

    out_albedo = vec4(base.rgb, 1.0);  // alpha 1 = "there is geometry here"
    out_normal = vec4(N, 0.0);
    out_position = vec4(v_world_pos, 1.0);
    out_material = vec4(metallic, roughness, occlusion, 0.0);
}
