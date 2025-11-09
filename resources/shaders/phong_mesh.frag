#version 330 core
in vec3 fragPos;
in vec3 fragNormal;
in vec3 vertColor;

out vec4 fragColor;

uniform vec3 light_pos;
uniform mat3 I_light;
uniform mat3 K_materials;
uniform float shininess;

void main()
{
    vec3 N = normalize(fragNormal);
    vec3 L = normalize(light_pos - fragPos);
    vec3 V = normalize(-fragPos);
    vec3 R = reflect(-L, N);

    float diff = max(dot(N, L), 0.0);
    float spec = diff > 0.0 ? pow(max(dot(R, V), 0.0), shininess) : 0.0;

    vec3 I_ambient  = I_light[2] * K_materials[2];
    vec3 I_diffuse  = I_light[0] * K_materials[0] * diff;
    vec3 I_specular = I_light[1] * K_materials[1] * spec;

    vec3 lighting = I_ambient + I_diffuse + I_specular;
    vec3 finalColor = clamp(lighting * vertColor, 0.0, 1.0);
    fragColor = vec4(finalColor, 1.0);
}
