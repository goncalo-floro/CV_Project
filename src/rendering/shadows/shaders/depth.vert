#version 330 core
// Depth pass, vertex stage: puts each vertex of a shadow caster where the
// LIGHT sees it (light clip space).

    in vec3 in_position;
    uniform mat4 u_model;
    uniform mat4 u_light_vp;

    void main(){
        gl_Position = u_light_vp * u_model * vec4(in_position, 1.0);
    }

