#version 460
#extension GL_ARB_shader_stencil_export : require
#extension GL_EXT_samplerless_texture_functions : require

// `binding::RESOURCES` and the one after it.
layout(set = 0, binding = 32) uniform texture2D depths;
layout(set = 0, binding = 33) uniform utexture2D stencils;

const float CODES = 16777216.0; // 2^24

// The nearest n / (2^24 - 1), as D3D11 converts (3.2.3.6 and 3.2.3.5 in the specification), for depths from 0 to 1. The
// product and the quotient do not fit into 32-bit floats, so this takes a way around both. Of all depths, only 2^-25 goes
// to the wrong side. It is just below the middle of two numbers, and D3D11 allows that.
float to_24_bits(float depth) {
    // depth * (2^24 - 1) = depth * 2^24 - depth, and the first part is only a change of the exponent.
    precise float scaled = depth * CODES;
    precise float whole = floor(scaled);
    precise float code = whole + floor((scaled - whole) - depth + 0.5);
    // For every code but 0, code / (2^24 - 1) rounds to the next float after code / 2^24.
    precise float below = code * (1.0 / CODES);
    return code == 0.0 ? 0.0 : uintBitsToFloat(floatBitsToUint(below) + 1u);
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    gl_FragDepth = to_24_bits(texelFetch(depths, at, 0).x);
    gl_FragStencilRefARB = int(texelFetch(stencils, at, 0).x);
}
