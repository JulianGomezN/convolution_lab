#version 330 core
// Bloom, paso 1 (R28.2): extrae los píxeles brillantes por encima de un umbral.
// Post-proceso de la etapa 3D a pantalla completa (fullscreen.vert), lectura con
// texelFetch. El desenfoque de este resultado se hace con el gaussiano separable 2D
// existente (blur_1d.frag); la suma final en bloom_combine.frag.

uniform sampler2D u_color;
uniform float u_threshold;  // luminancia por encima de la cual algo "brilla"

out vec4 frag_color;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 c = texelFetch(u_color, p, 0).rgb;
    float luma = dot(c, vec3(0.299, 0.587, 0.114));  // Rec.601 (S4)
    frag_color = (luma >= u_threshold) ? vec4(c, 1.0) : vec4(0.0, 0.0, 0.0, 1.0);
}
