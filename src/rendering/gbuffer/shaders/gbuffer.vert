#version 330 core
// G-buffer pass, vertex stage: model space -> world space -> clip space.
//
// Room meshes (rendering.gpu_scene) have no texture coordinates: their
// vertex array leaves in_uv unbound, so it reads (0, 0).

in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_color;  // linear RGB (room colours; white for textured meshes)

uniform mat4 u_model;      // local -> world (no scale: rotation + move)
uniform mat4 u_view_proj;  // world -> clip (camera)

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;

void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world_pos = world.xyz;
    // Without scaling, the rotation part of the model matrix is enough
    // to turn normals.
    v_normal = mat3(u_model) * in_normal;
    v_uv = in_uv;
    v_color = in_color;
    gl_Position = u_view_proj * world;
}
