#version 330 core
in vec3 v_color;
in vec3 v_normal;
in vec3 v_worldpos;

uniform vec3 light_pos;
uniform mat3 I_light;      // [diffuse | specular | ambient] as columns
uniform mat3 K_materials;  // [diffuse | specular | ambient] as columns
uniform float shininess;

out vec4 FragColor;

void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(light_pos - v_worldpos);
    vec3 V = normalize(-v_worldpos);
    vec3 R = reflect(-L, N);

    float NdotL = max(dot(N, L), 0.0);
    float RdotV = pow(max(dot(R, V), 0.0), shininess);

    vec3 diffuse  = I_light[0] * K_materials[0] * NdotL;
    vec3 specular = I_light[1] * K_materials[1] * (NdotL > 0.0 ? RdotV : 0.0);
    vec3 ambient  = I_light[2] * K_materials[2];

    vec3 base = v_color;
    vec3 color = (diffuse + specular + ambient) * base;
    FragColor = vec4(color, 1.0);
}
