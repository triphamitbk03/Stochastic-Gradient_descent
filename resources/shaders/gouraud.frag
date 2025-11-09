#version 330 core

in vec3 colorInterp;
out vec4 out_color;

void main()
{
    out_color = vec4(colorInterp, 1.0);
}
