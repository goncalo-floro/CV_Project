// Uniforms filled by ShadowSystem.bind() and the two questions a lighting
// shader asks. Pasted after shadow_sampling.glsl (glsl_system_library()).
// The sizes must match MAX_SPOT_SHADOWS / MAX_POINT_SHADOWS in system.py.

uniform int u_shadow_pcf_radius;

uniform int u_spot_shadow_count;
uniform sampler2DShadow u_spot_maps[4];
uniform mat4 u_spot_vp[4];
uniform vec3 u_spot_pos[4];
uniform float u_spot_texel[4];

uniform int u_point_shadow_count;
uniform sampler2DShadow u_point_maps[2];
uniform mat4 u_point_face_vp0[6];
uniform mat4 u_point_face_vp1[6];
uniform vec3 u_point_pos[2];
uniform float u_point_far[2];
uniform float u_point_texel[2];

// GLSL 330 only lets an array of samplers be indexed with a constant, hence
// one explicit branch per slot instead of u_spot_maps[slot].
#define SPOT_SHADOW(i) spot_shadow(u_spot_maps[i], u_spot_vp[i], u_spot_texel[i], \
    world_pos, normal, normalize(u_spot_pos[i] - world_pos), u_shadow_pcf_radius)

// Visibility (0..1) of the spot light in "slot" (ShadowSystem.slot_of).
float spot_visibility(int slot, vec3 world_pos, vec3 normal) {
    if (slot < 0 || slot >= u_spot_shadow_count) {
        return 1.0;  // this light has no shadow map
    }
    if (slot == 0) return SPOT_SHADOW(0);
    if (slot == 1) return SPOT_SHADOW(1);
    if (slot == 2) return SPOT_SHADOW(2);
    return SPOT_SHADOW(3);
}

#define POINT_SHADOW(i, faces) point_shadow(u_point_maps[i], faces, u_point_pos[i], \
    u_point_far[i], u_point_texel[i], world_pos, normal, u_shadow_pcf_radius)

// Visibility (0..1) of the point light in "slot" (ShadowSystem.slot_of).
float point_visibility(int slot, vec3 world_pos, vec3 normal) {
    if (slot < 0 || slot >= u_point_shadow_count) {
        return 1.0;
    }
    if (slot == 0) return POINT_SHADOW(0, u_point_face_vp0);
    return POINT_SHADOW(1, u_point_face_vp1);
}
