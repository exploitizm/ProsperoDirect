#version 450
// Triangles of every kind a culling shader decides about, from the vertex number alone: both windings, sizes from a hundredth
// of a pixel to a third of the screen, thin ones, ones without area, and ones off the screen or behind the viewer.
layout(location = 0) flat out vec4 color;
uint mix_(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ x >> 16; }
float unit(uint a, uint b) { return float(mix_(a * 16u + b + 1u) >> 8) / 16777216.0; }
void main() {
    uint t = uint(gl_VertexIndex) / 3u, k = uint(gl_VertexIndex) % 3u, kind = t % 16u;
    float size = exp2(-16.0 + 14.0 * unit(t, 0u));
    vec2 at = vec2(unit(t, 1u), unit(t, 2u)) * 2.6 - 1.3;
    vec2 p = at + size * (vec2(unit(t, 3u + 2u * k), unit(t, 4u + 2u * k)) * 2.0 - 1.0);
    if (kind == 1u) p.y = at.y + (p.x - at.x) * 0.5;                        // no area
    if (kind == 2u) p.x = at.x + (p.x - at.x) * 0.001;                      // thin
    if (kind == 3u) p = at + 3.0 * (p - at) / size;                         // larger than the screen's edge
    float w = 1.0;
    if (kind == 4u) w = unit(t, 9u + k) * 2.0 - 0.5;                        // some corners behind the viewer
    if (kind == 5u) w = 0.5 + unit(t, 9u + k) * 4.0;
    gl_Position = vec4(p * w, 0.5 * w, w);
    color = vec4(unit(t, 12u), unit(t, 13u), unit(t, 14u), 1.0);
}
