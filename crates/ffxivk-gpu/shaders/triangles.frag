#version 460
#extension GL_EXT_samplerless_texture_functions : require

// `binding::RESOURCES`. Letters are as large there as on the screen, so nothing has to be filtered.
layout(set = 0, binding = 32) uniform texture2D letters;

layout(location = 0) in vec2 texel;
layout(location = 1) in vec4 color;

layout(location = 0) out vec4 result;

void main() {
    result = color * texelFetch(letters, ivec2(texel), 0);
}
