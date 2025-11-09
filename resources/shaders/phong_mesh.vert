#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 color;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform mat3 normalMat;

out vec3 fragPos;
out vec3 fragNormal;
out vec3 vertColor;

void main()
{
    vec4 viewPos = view * model * vec4(position, 1.0);
    fragPos = viewPos.xyz;
    fragNormal = normalize(normalMat * normal);
    vertColor = color;
    gl_Position = projection * viewPos;
}
