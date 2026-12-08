#version 330 core
// Shows one G-buffer attachment as a picture (debug view, key G).
// Runs with fullscreen.vert. Output alpha is always 1: the window draws
// the pipeline's image with blending on.

in vec2 v_uv;

uniform sampler2D u_albedo;
uniform sampler2D u_normal;
uniform sampler2D u_position;
uniform sampler2D u_material;
uniform sampler2D u_depth;

uniform int u_mode;          // 0 albedo, 1 normal, 2 position, 3 depth, 4 material
uniform float u_near;        // camera planes (ui/first_person.py)
uniform float u_far;
uniform float u_depth_range; // metres shown from white (near) to black
uniform vec3 u_background;   // linear colour where there is no geometry

out vec4 frag_color;

vec3 linear_to_srgb(vec3 c) {
    vec3 low = c * 12.92;
    vec3 high = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(high, low, vec3(lessThanEqual(c, vec3(0.0031308))));
}

void main() {
    vec4 albedo = texture(u_albedo, v_uv);
    vec3 color;
    if (albedo.a < 0.5) {
        color = u_background;  // nothing was drawn on this pixel
    } else if (u_mode == 0) {
        color = albedo.rgb;
    } else if (u_mode == 1) {
        // Directions -1..1 as colours 0..1: +X red, +Y green, +Z (up) blue.
        // Already a picture, not light: shown without the sRGB curve.
        frag_color = vec4(normalize(texture(u_normal, v_uv).xyz) * 0.5 + 0.5, 1.0);
        return;
    } else if (u_mode == 2) {
        // One colour band per metre along each axis.
        frag_color = vec4(fract(texture(u_position, v_uv).xyz), 1.0);
        return;
    } else if (u_mode == 3) {
        // Hardware depth (0..1, not linear) back to metres from the eye.
        float z = texture(u_depth, v_uv).r * 2.0 - 1.0;
        float metres = 2.0 * u_near * u_far / (u_far + u_near - z * (u_far - u_near));
        float shade = 1.0 - clamp(metres / u_depth_range, 0.0, 1.0);
        frag_color = vec4(vec3(shade), 1.0);
        return;
    } else {
        // Metallic in red, roughness in green, occlusion in blue.
        frag_color = vec4(texture(u_material, v_uv).rgb, 1.0);
        return;
    }
    // Albedo and background are linear colours: encode them for the screen.
    frag_color = vec4(linear_to_srgb(color), 1.0);
}
