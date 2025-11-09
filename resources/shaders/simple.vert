#version 330 core
layout (location = 0) in vec3 in_pos;
layout (location = 1) in vec3 in_normal;
layout (location = 2) in vec3 in_color;

uniform mat4 projection;
uniform mat4 modelview;
uniform mat4 normalMat;

out vec3 v_color;
out vec3 v_normal;
out vec3 v_worldpos;

void main() {
    vec4 wp = modelview * vec4(in_pos, 1.0);
    v_worldpos = wp.xyz;
    v_normal = mat3(normalMat) * in_normal;
    v_color = in_color;
    gl_Position = projection * wp;
}
