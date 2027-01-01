// The scene of the mesh probe, shared by its shaders. A grid of patches, each 5 x 5 vertices and 4 x 4 x 2 triangles, all worked
// out from numbers, so that a vertex shader, a mesh shader and a mesh shader behind a task shader must draw the same picture.
// PATCHES are drawn when the vertex and mesh shader run alone. Behind a task shader, patch p is drawn if keep(p).
layout(push_constant) uniform Push { uint across, down, only, seed; } push;   // only: 0 all patches, 1 those of keep(), 2 none, 3 the first few triangles of each

uint mix_(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ x >> 16; }
float unit(uint a, uint b) { return float(mix_(a * 16u + b + 1u + push.seed) >> 8) / 16777216.0; }
bool keep(uint p) { return push.only == 3u || push.only != 2u && (mix_(p + push.seed) & 3u) != 0u && p / 32u % 5u != 2u; }   // whole groups of 32 without any, too

uint triangles(uint p) { uint n = mix_(p + push.seed + 7u) % 12u; return push.only != 3u ? 32u : n > 8u ? 0u : n; }

// precise: the compiler may not fuse operations, which it would do differently in each kind of shader
vec4 corner(uint p, uint v) {                                        // v: 0 to 24, in a 5 x 5 grid
    vec2 cell = vec2(p % push.across, p / push.across), at = vec2(v % 5u, v / 5u) / 4.0;
    precise vec2 bend = vec2(unit(p, 0u), unit(p, 1u)) * 0.4 * at.yx * (1.0 - at.yx);
    precise float w = 0.75 + 0.5 * unit(p, 2u) * at.x;
    precise vec2 q = (cell + 0.05 + 0.9 * at + bend * 0.2) / vec2(push.across, push.down) * 2.0 - 1.0;
    precise vec4 r = vec4(q * w, (0.2 + 0.6 * unit(p, 3u)) * w, w);
    return r;
}
vec4 tint(uint p, uint v) { precise vec4 r = vec4(unit(p, 4u), float(v) / 24.0, unit(p, 5u + v % 4u), 1.0); return r; }
uvec3 triangle(uint t) {                                             // t: 0 to 31
    uint c = t / 2u, a = c / 4u * 5u + c % 4u;
    return (t & 1u) == 0u ? uvec3(a, a + 1u, a + 5u) : uvec3(a + 1u, a + 6u, a + 5u);
}
