#version 330 core
// Bloom, paso 3 (R28.2): suma el color original y el brillo desenfocado.
// Post-proceso de la etapa 3D a pantalla completa, lectura con texelFetch.

uniform sampler2D u_color;   // escena original
uniform sampler2D u_bloom;   // brillo extraído y desenfocado (gaussiano separable 2D)
uniform float u_intensity;   // peso del bloom sumado

out vec4 frag_color;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 base = texelFetch(u_color, p, 0).rgb;
    vec3 glow = texelFetch(u_bloom, p, 0).rgb;
    frag_color = vec4(clamp(base + u_intensity * glow, 0.0, 1.0), 1.0);
}
