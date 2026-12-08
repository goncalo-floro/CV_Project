#version 330 core
// One triangle that covers the whole viewport, made from gl_VertexID
// (draw 3 vertices with an empty vertex array: no vertex buffer needed).
// Vertices (0,0), (2,0), (0,2) in UV; the part outside the screen is clipped.

out vec2 v_uv;

void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
