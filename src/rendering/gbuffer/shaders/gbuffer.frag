// G-buffer pass, fragment stage: store what the lighting needs, per pixel.
// Outputs follow rendering/gbuffer/targets.py (ATTACHMENTS).
// Assembled by GBufferPass after "#version", GLSL_SRGB and material.glsl
// (uniforms, sample_surface).

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;

uniform vec3 u_eye;
uniform vec3 u_glow;  // linear; black = an ordinary surface, lit by the lamps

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
    out_albedo = vec4(color, 1.0);  // alpha 1 = "there is geometry here"
    out_normal = vec4(s.N, 0.0);
    out_position = vec4(v_world_pos, 1.0);
    out_material = vec4(s.metallic, s.roughness, s.occlusion, glows ? 1.0 : 0.0);
}
