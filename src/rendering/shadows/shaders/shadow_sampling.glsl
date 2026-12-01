// Shadow sampling library: "does the light see this point?" -> 1 lit, 0 shadow.
// No #version line: glsl_library() returns this text and the caller pastes it
// into its own shader, right after its #version (GLSL 330 has no #include).
//

const float NORMAL_OFFSET_TEXELS = 1.5;  

const float SLOPE_BIAS_TEXELS = 1.0; 
const int MAX_PCF_RADIUS = 3;  

float spot_shadow_compare(sampler2DShadow shadow_map, mat4 light_vp,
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
    float lit = 0.0;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            vec2 offset = vec2(float(x), float(y)) * texel_uv;
            // The GPU compares coord.z with the stored depths (2x2 texels,
            // bilinear) and returns how much of it is lit: 0..1.
            lit += texture(shadow_map, vec3(coord.xy + offset, coord.z));
        }
    }
    float side = float(2 * radius + 1);
    return lit / (side * side);
}


float spot_shadow(sampler2DShadow shadow_map, mat4 light_vp, float texel_size,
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
    return spot_shadow_compare(shadow_map, light_vp, shifted, pcf_radius);
}
