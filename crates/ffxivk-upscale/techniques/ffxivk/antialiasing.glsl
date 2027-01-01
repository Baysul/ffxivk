#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require

// Shared by the passes. The history has
// 2x2 texels for each pixel: moved by parts of a pixel in every frame, one of the same size would lose its detail.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
// What the threads of a group share counts on this. With another size, this is an array of no length, which is an error.
const int GROUP_HAS_TO_BE_8X8[gl_WorkGroupSize == uvec3(8, 8, 1) ? 1 : 0] = int[](0);

layout(push_constant) uniform Constants
{
    ivec2 size;
    // Where this frame's jitter put what belongs at a pixel's centre, in pixels.
    vec2 jitter;
    // Makes pixels of the motion.
    vec2 motionScale;
    // What came before has nothing to do with it.
    uint isNew;
} frame;

// What the game has can be no number at all. That must not get into the history, or it would spread from there.
vec3 safe(vec3 color)
{
    return mix(clamp(color, 0.0, 1.0), vec3(0.0), isnan(color));
}

// Colours of the history between the threads of a group, 10 bits for each. The graphics card is much faster if the threads read and write
// blocks of 8x8 texels together, and not each its own ones. A group has 32x32 of the history.
const int SIDE = 32;

uint packed(vec3 color)
{
    uvec3 bits = uvec3(clamp(color, 0.0, 1.0) * 1023.0 + 0.5);
    return bits.x | bits.y << 10 | bits.z << 20;
}

vec3 unpacked(uint bits)
{
    return vec3(bits & 1023u, bits >> 10 & 1023u, bits >> 20 & 1023u) / 1023.0;
}

// Sharpness of the filter that moves the history. 0.5 is Catmull-Rom.
const float SHARP = 0.5;
// How much nearer something was, as a logarithm, to have hidden what is here now.
const float HIDDEN = 1.5;
// How much nearer something around a block of 2x2 pixels is, as a logarithm, to make it an edge.
const float EDGE = 0.02;
// From this many pixels of motion in a frame on, something counts as moving.
const float MOVES = 0.02;
// The history stands for up to 16 samples, in 8 bits.
const float COUNT_STEPS = 12.0;
// How much of the jitter the history follows when it says what a sample should show.
const float FOLLOWS = 1.0;
// How far around a pixel samples say whether its history is wrong, and how far they count for a quarter of a pixel: all as standard deviations, in pixels.
const float AROUND = 1.25, OWN_STILL = 0.33, OWN_MOVING = 0.29, FILL = 0.5;
// From how much agreement on, against chance, the history begins to count as wrong, and from when on it does as a whole.
const vec2 AGREES_STILL = vec2(3.0, 9.0), AGREES_MOVING = vec2(0.0, 3.1);
const float CHANCE = 0.007, MOST = 1.0;
// The same for the light, over 16x16 pixels.
const vec2 LIGHT_AGREES = vec2(2.0, 5.0);
const float LIGHT_CHANCE = 0.0005;
// How little the old and the new picture have to match for a cut, from 0 to 1, and how far apart the brightness in the new one has to be at least.
const float CUT_MATCH = 0.5, CUT_LEAST = 1e-05;
// How many standard deviations of the colours around the history may be away from their mean, and how many more if it stands for some samples.
const float BOX = 0.85, BOX_TRUSTED = 1.2;
// How much a history forgets that had to be moved into the box.
const float FORGETS = 1.1;
// How far a new sample may lead out of the colours around, as a part of their range.
const float BEYOND = 0.1;
// For how many samples a history can stand.
const float LONGEST_STILL = 14.0, LONGEST_MOVING = 3.0, LONGEST_FAST = 0.95, FIRST = 0.6;
// Thin objects, such as the rims of glasses and strings: how much nearer than what is on both sides something is then, as a logarithm.
const vec2 THIN = vec2(0.0005, 0.002);
// From how many pixels of motion in a frame on they are not remembered, and for how many frames they are.
const vec2 THIN_MOVES = vec2(0.3, 1.0);
const float THIN_FRAMES = 4.0;
// If this much of 16x16 pixels is thin, it is grass or leaves, which sway without telling.
const vec2 THIN_SHARE = vec2(0.04, 0.1);
// For how many samples the history of a thin object can stand.
const float LONGEST_THIN = 8.0;
// How far from a sample a quarter of a pixel still learns from it, and how much the others learn where something moves.
const float REACH = 0.35, REACH_MOVING = 0.0;
