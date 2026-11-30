// Shadow sampling library: "does the light see this point?" -> 1 lit, 0 shadow.
// No #version line: glsl_library() returns this text and the caller pastes it
// into its own shader, right after its #version (GLSL 330 has no #include).
//

const float NORMAL_OFFSET_TEXELS = 1.5;  

const float SLOPE_BIAS_TEXELS = 1.0;  
float spot_shadow_compare(sampler2D shadow_map, mat4 light_vp, vec3 world_pos) {
    vec4 clip = light_vp * vec4(world_pos, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;  // behind the light, so lit
    }

    vec3 coord = clip.xyz / clip.w * 0.5 + 0.5;  // perspective divide

    if (coord.x < 0.0 || coord.x > 1.0 || coord.y < 0.0 || coord.y > 1.0 || coord.z < 0.0 || coord.z > 1.0) {
        return 1.0;  // outside the light's frustum, so lit
    }

    float stored_depth = texture(shadow_map, coord.xy).r;
    return stored_depth < coord.z ? 0.0 : 1.0;
}

float spot_shadow(sampler2D shadow_map, mat4 light_vp, float texel_size,
                  vec3 world_pos, vec3 normal, vec3 to_light) {
    float distance_m = (light_vp * vec4(world_pos, 1.0)).w;
    float texel_m = texel_size * max(distance_m, 0.0);
    float cos_theta = clamp(dot(normal, to_light), 0.0, 1.0);
    vec3 shifted = world_pos + normal * (NORMAL_OFFSET_TEXELS * texel_m) + to_light * (SLOPE_BIAS_TEXELS * texel_m * (1.0 - cos_theta));
    return spot_shadow_compare(shadow_map, light_vp, shifted);}
