#version 330 core
// Point light depth pass, vertex stage: like depth.vert, but it also hands
// the world position to the fragment stage, which measures the distance.
in vec3 in_position;

uniform mat4 u_model;
uniform mat4 u_light_vp;   // the matrix of the face being drawn

out vec3 v_world_pos;

void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world_pos = world.xyz;
    gl_Position = u_light_vp * world;
}
