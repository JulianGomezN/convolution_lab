#version 330 core
// Fragment shader de la escena 3D (etapa de geometría, R18). Iluminación difusa
// simple y salida al G-buffer (color + normales); la profundidad la da el z-buffer.
// Implementación completa en la tarea 25 (vista de niveles coloreada en la 29).

in vec3 v_normal;
in float v_level;

layout(location = 0) out vec4 out_color;   // RGBA8: entrada de la etapa de imagen
layout(location = 1) out vec4 out_normal;  // normales en espacio de vista (G-buffer)

uniform vec3 u_light_dir;     // dirección de la luz en espacio de vista
uniform int u_level_view;     // 1: colorear por nivel de LOD (depuración, R25.5)
uniform vec3 u_level_color;   // color del nivel cuando u_level_view = 1

void main() {
    vec3 n = normalize(v_normal);
    float diff = max(dot(n, normalize(-u_light_dir)), 0.0);
    vec3 base = (u_level_view == 1) ? u_level_color : vec3(0.75);
    vec3 rgb = base * (0.2 + 0.8 * diff);
    out_color = vec4(rgb, 1.0);
    out_normal = vec4(n * 0.5 + 0.5, 1.0);
}
