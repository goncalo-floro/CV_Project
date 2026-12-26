#version 330 core
// Point light depth pass, fragment stage: store the straight-line distance to
// the light, as a fraction of the range, instead of the perspective depth.
in vec3 v_world_pos;

uniform vec3 u_light_pos;
uniform float u_far;

void main() {
    gl_FragDepth = length(v_world_pos - u_light_pos) / u_far;
}
