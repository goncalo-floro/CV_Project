// Shadow sampling library: "does the light see this point?" -> 1 lit, 0 shadow.
// No #version line: glsl_library() returns this text and the caller pastes it
// into its own shader, right after its #version (GLSL 330 has no #include).
//
// TODO(Francisco, Etapa 2) - see docs/sombras/02_etapa2.md (passos 5 and 6).
// Until then both functions answer "lit" (1.0), so shaders that call them
// already compile and simply show no shadows.

float spot_shadow_compare(sampler2D shadow_map, mat4 light_vp, vec3 world_pos) {
    return 1.0;  // TODO(Francisco): passo 5
}

float spot_shadow(sampler2D shadow_map, mat4 light_vp, float texel_size,
                  vec3 world_pos, vec3 normal, vec3 to_light) {
    return 1.0;  // TODO(Francisco): passo 6
}
