#version 330 core
// Contornos estilo cómic (R28.1): Sobel sobre el G-buffer de profundidad y normales.
// Shader de post-proceso de la etapa 3D (shaders/scene3d/), a pantalla completa con
// fullscreen.vert. Lee con texelFetch (sin matrices); detecta bordes donde la
// profundidad o la normal cambian bruscamente, y los pinta sobre el color.

uniform sampler2D u_color;   // color de la escena (RGBA8 subido como f)
uniform sampler2D u_normal;  // normales en [0, 1] (n*0.5+0.5)
uniform sampler2D u_depth;   // profundidad [0, 1]
uniform int u_use_normal;    // 1: incluir bordes de normales
uniform int u_use_depth;     // 1: incluir bordes de profundidad
uniform float u_threshold;   // umbral de magnitud de borde
uniform vec3 u_edge_color;   // color del contorno

out vec4 frag_color;

// Magnitud Sobel de un canal escalar leído de un sampler.
float sobel_scalar(sampler2D t, ivec2 p, int channel) {
    float s[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            s[r * 3 + c] = texelFetch(t, clamp(p + ivec2(c - 1, r - 1), ivec2(0), textureSize(t, 0) - 1), 0)[channel];
        }
    }
    float gx = (s[2] + 2.0 * s[5] + s[8]) - (s[0] + 2.0 * s[3] + s[6]);
    float gy = (s[6] + 2.0 * s[7] + s[8]) - (s[0] + 2.0 * s[1] + s[2]);
    return length(vec2(gx, gy));
}

// Magnitud Sobel de un vector (normales): suma de las magnitudes por componente.
float sobel_vec3(sampler2D t, ivec2 p) {
    return sobel_scalar(t, p, 0) + sobel_scalar(t, p, 1) + sobel_scalar(t, p, 2);
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 color = texelFetch(u_color, clamp(p, ivec2(0), textureSize(u_color, 0) - 1), 0);
    float edge = 0.0;
    if (u_use_depth == 1) {
        edge += sobel_scalar(u_depth, p, 0);
    }
    if (u_use_normal == 1) {
        edge += sobel_vec3(u_normal, p);
    }
    float e = step(u_threshold, edge);  // 1 si hay borde
    vec3 rgb = mix(color.rgb, u_edge_color, e);
    frag_color = vec4(rgb, 1.0);
}
