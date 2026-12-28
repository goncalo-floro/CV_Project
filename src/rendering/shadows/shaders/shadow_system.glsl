// Uniforms filled by ShadowSystem.bind() and the two questions a lighting
// shader asks. Pasted after shadow_sampling.glsl (glsl_system_library()).
// The sizes must match MAX_SPOT_SHADOWS / MAX_POINT_SHADOWS in system.py and
// ATLAS_COLUMNS in atlas.py.
const int MAX_SPOT_SHADOWS = 16;
const int MAX_POINT_SHADOWS = 16;
const int ATLAS_COLUMNS = 4;

uniform int u_shadow_pcf_radius;

uniform int u_spot_shadow_count;
uniform sampler2DShadow u_spot_maps;  // atlas, one tile per slot
uniform int u_spot_map_size;          // texels per side of a tile
uniform mat4 u_spot_vp[MAX_SPOT_SHADOWS];
uniform vec3 u_spot_pos[MAX_SPOT_SHADOWS];
uniform float u_spot_texel[MAX_SPOT_SHADOWS];

uniform int u_point_shadow_count;
uniform sampler2DShadow u_point_maps;  // atlas, 3x2 faces per slot
uniform int u_point_face_size;         // texels per side of a face
uniform float u_point_half_tan;
uniform vec3 u_point_pos[MAX_POINT_SHADOWS];
uniform float u_point_far[MAX_POINT_SHADOWS];
uniform float u_point_texel[MAX_POINT_SHADOWS];

// Column and row of a slot in its atlas.
vec2 atlas_cell(int slot) {
    return vec2(float(slot % ATLAS_COLUMNS), float(slot / ATLAS_COLUMNS));
}

// Visibility (0..1) of the spot light in "slot" (ShadowSystem.slot_of).
float spot_visibility(int slot, vec3 world_pos, vec3 normal) {
    if (slot < 0 || slot >= u_spot_shadow_count) {
        return 1.0;  // this light has no shadow map
    }
    vec2 size = float(u_spot_map_size) / vec2(textureSize(u_spot_maps, 0));
    return spot_shadow(u_spot_maps, vec4(atlas_cell(slot) * size, size), u_spot_vp[slot],
                       u_spot_texel[slot], world_pos, normal,
                       normalize(u_spot_pos[slot] - world_pos), u_shadow_pcf_radius);
}

// Visibility (0..1) of the point light in "slot" (ShadowSystem.slot_of).
float point_visibility(int slot, vec3 world_pos, vec3 normal) {
    if (slot < 0 || slot >= u_point_shadow_count) {
        return 1.0;
    }
    float face = float(u_point_face_size);
    return point_shadow(u_point_maps, atlas_cell(slot) * vec2(3.0, 2.0) * face, face,
                        u_point_half_tan, u_point_pos[slot], u_point_far[slot],
                        u_point_texel[slot], world_pos, normal, u_shadow_pcf_radius);
}

uniform int u_sun_shadow_count;
uniform sampler2DShadow u_sun_map;
uniform mat4 u_sun_vp;
uniform float u_sun_texel;

// Visibility (0..1) of the sun, which is in direction "to_sun". An
// orthographic projection has clip.w = 1, so spot_shadow works unchanged.
float sun_visibility(vec3 world_pos, vec3 normal, vec3 to_sun) {
    if (u_sun_shadow_count == 0) {
        return 1.0;
    }
    return spot_shadow(u_sun_map, vec4(0.0, 0.0, 1.0, 1.0), u_sun_vp, u_sun_texel, world_pos, normal, to_sun,
                       u_shadow_pcf_radius);
}
