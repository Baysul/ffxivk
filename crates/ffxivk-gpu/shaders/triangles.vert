#version 460

// Everything is worked out already: places from -1 to 1, and texels of the texture.
layout(location = 0) in vec2 place;
layout(location = 1) in vec2 texel;
layout(location = 2) in vec4 color;

layout(location = 0) out vec2 out_texel;
layout(location = 1) out vec4 out_color;

void main() {
    gl_Position = vec4(place, 0.0, 1.0);
    out_texel = texel;
    out_color = color;
}
