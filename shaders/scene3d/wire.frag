#version 330 core
// Color plano del alambre de los volúmenes envolventes (R26.6).
// Implementación completa en la tarea 32.

out vec4 out_color;

uniform vec3 u_wire_color;

void main() {
    out_color = vec4(u_wire_color, 1.0);
}
