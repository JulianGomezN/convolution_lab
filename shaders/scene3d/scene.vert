#version 330 core
// Vertex shader de la escena 3D (etapa de geometría, relajación acotada R18).
// Usa matrices modelo/vista/proyección legítimamente: estos shaders viven en
// shaders/scene3d/ y quedan fuera de las restricciones 2D de R2 (test_constraints
// acotado a shaders/, R18.3). Implementación completa en la tarea 25.

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
// Atributos por instancia (instancing, R23.4): matriz modelo (4 columnas) y nivel.
layout(location = 2) in mat4 in_model;
layout(location = 6) in float in_level;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_normal;
out float v_level;

void main() {
    mat4 mv = u_view * in_model;
    v_normal = mat3(mv) * in_normal;
    v_level = in_level;
    gl_Position = u_proj * mv * vec4(in_pos, 1.0);
}
