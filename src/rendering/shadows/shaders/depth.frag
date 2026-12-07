#version 330 core
// Depth pass, fragment stage (given).
//
// Nothing to write: the framebuffer has no colour attachment, and the GPU
// stores the fragment's depth (gl_FragCoord.z) in the depth texture by
// itself, keeping the nearest one thanks to the depth test. An empty main is
// the cheapest possible fragment shader.
void main() {
}
