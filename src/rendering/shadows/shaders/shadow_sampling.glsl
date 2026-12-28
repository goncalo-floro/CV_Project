// Shadow sampling library: "does the light see this point?" -> 1 lit, 0 shadow.
// No #version line: glsl_library() returns this text and the caller pastes it
// into its own shader, right after its #version (GLSL 330 has no #include).
//

const float NORMAL_OFFSET_TEXELS = 1.5;  

const float SLOPE_BIAS_TEXELS = 1.0; 
const int MAX_PCF_RADIUS = 3;  

// tile: the part of the texture that holds this map, (x, y, width, height) in
// 0..1. A map with a texture of its own uses vec4(0, 0, 1, 1).
float spot_shadow_compare(sampler2DShadow shadow_map, vec4 tile, mat4 light_vp,
                          vec3 world_pos, int pcf_radius) {
    vec4 clip = light_vp * vec4(world_pos, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;  // behind the light, so lit
    }

    vec3 coord = clip.xyz / clip.w * 0.5 + 0.5;  // perspective divide, -> 0..1

    if (coord.x < 0.0 || coord.x > 1.0 || coord.y < 0.0 || coord.y > 1.0
            || coord.z < 0.0 || coord.z > 1.0) {
        return 1.0;  // outside the light's frustum, so lit
    }

    int radius = clamp(pcf_radius, 0, MAX_PCF_RADIUS);
    vec2 texel_uv = 1.0 / vec2(textureSize(shadow_map, 0));
    vec2 centre = tile.xy + coord.xy * tile.zw;
    // Half a texel inside, so that the filter never reads the next tile.
    vec2 low = tile.xy + 0.5 * texel_uv, high = tile.xy + tile.zw - 0.5 * texel_uv;
    float lit = 0.0;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            vec2 offset = vec2(float(x), float(y)) * texel_uv;
            // The GPU compares coord.z with the stored depths (2x2 texels,
            // bilinear) and returns how much of it is lit: 0..1.
            lit += texture(shadow_map, vec3(clamp(centre + offset, low, high), coord.z));
        }
    }
    float side = float(2 * radius + 1);
    return lit / (side * side);
}


float spot_shadow(sampler2DShadow shadow_map, vec4 tile, mat4 light_vp, float texel_size,
                  vec3 world_pos, vec3 normal, vec3 to_light, int pcf_radius) {
    float distance_m = (light_vp * vec4(world_pos, 1.0)).w;
    float texel_m = texel_size * max(distance_m, 0.0);
    float cos_theta = clamp(dot(normal, to_light), 0.0, 1.0);
    // A wider kernel reads texels further from the point, so the slope bias
    // grows with it (radius 0 -> x1, radius 3 -> x4).
    float kernel_texels = 1.0 + float(clamp(pcf_radius, 0, MAX_PCF_RADIUS));
    vec3 shifted = world_pos
                 + normal * (NORMAL_OFFSET_TEXELS * texel_m)
                 + to_light * (SLOPE_BIAS_TEXELS * kernel_texels * texel_m * (1.0 - cos_theta));
    return spot_shadow_compare(shadow_map, tile, light_vp, shifted, pcf_radius);
}

// --- Point light: 3x2 atlas holding distance / far ---------------------------

// Which of the six cameras sees this direction: the axis with the largest
// component. Same order as CUBE_FACES in lights.py: +X -X +Y -Y +Z -Z.
int point_face(vec3 dir) {
    vec3 a = abs(dir);
    if (a.x >= a.y && a.x >= a.z) {
        return dir.x >= 0.0 ? 0 : 1;
    }
    if (a.y >= a.z) {
        return dir.y >= 0.0 ? 2 : 3;
    }
    return dir.z >= 0.0 ? 4 : 5;
}

// Where a direction falls on its face, 0..1. The same cameras as CUBE_FACES,
// written out: their matrices would not fit in the uniforms of many lights.
// half_tan: tan(fov / 2) of the face cameras.
vec2 point_face_uv(int face, vec3 dir, float half_tan) {
    vec3 a = abs(dir);
    vec2 p;  // right, up; the axis points away from the light
    if (face == 0) p = vec2(-dir.y, dir.z);
    else if (face == 1) p = vec2(dir.y, dir.z);
    else if (face == 2) p = vec2(dir.x, dir.z);
    else if (face == 3) p = vec2(-dir.x, dir.z);
    else if (face == 4) p = vec2(-dir.x, dir.y);
    else p = vec2(dir.x, dir.y);
    return p / (max(a.x, max(a.y, a.z)) * half_tan) * 0.5 + 0.5;
}

// origin: lower left texel of this light's 3x2 faces; face_size: in texels.
float point_shadow_compare(sampler2DShadow atlas, vec2 origin, float face_size,
                           float half_tan, vec3 light_pos, float far_m,
                           vec3 world_pos, int pcf_radius) {
    vec3 from_light = world_pos - light_pos;
    float distance_m = length(from_light);
    if (distance_m >= far_m) {
        return 1.0;  // beyond the light's range: nothing was recorded there
    }

    int face = point_face(from_light);
    vec2 tile = vec2(float(face % 3), float(face / 3));
    vec2 face_uv = point_face_uv(face, from_light, half_tan);
    vec2 atlas_uv = (origin + (tile + face_uv) * face_size) / vec2(textureSize(atlas, 0));

    int radius = clamp(pcf_radius, 0, MAX_PCF_RADIUS);
    vec2 texel_uv = 1.0 / vec2(textureSize(atlas, 0));
    float reference = distance_m / far_m;                       // same unit as stored
    float lit = 0.0;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            vec2 offset = vec2(float(x), float(y)) * texel_uv;
            lit += texture(atlas, vec3(atlas_uv + offset, reference));
        }
    }
    float side = float(2 * radius + 1);
    return lit / (side * side);
}

float point_shadow(sampler2DShadow atlas, vec2 origin, float face_size,
                   float half_tan, vec3 light_pos, float far_m, float texel_size, vec3 world_pos, vec3 normal,
                   int pcf_radius) {
    vec3 to_light = light_pos - world_pos;
    vec3 a = abs(to_light);
    float axis_m = max(a.x, max(a.y, a.z));       // depth along the face's axis
    float texel_m = texel_size * axis_m;
    vec3 L = normalize(to_light);
    float cos_theta = clamp(dot(normal, L), 0.0, 1.0);
    float kernel_texels = 1.0 + float(clamp(pcf_radius, 0, MAX_PCF_RADIUS));
    vec3 shifted = world_pos
                 + normal * (NORMAL_OFFSET_TEXELS * texel_m)
                 + L * (SLOPE_BIAS_TEXELS * kernel_texels * texel_m * (1.0 - cos_theta));
    return point_shadow_compare(atlas, origin, face_size, half_tan, light_pos, far_m,
                                shifted, pcf_radius);
}
