#version 460
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"
layout(location = 0) out vec4 color;
void main() {                                                        // 96 vertices a patch
    uint p = uint(gl_VertexIndex) / 96u, k = uint(gl_VertexIndex) % 96u, v = triangle(k / 3u)[k % 3u];
#ifdef INSTANCE
    p = uint(gl_InstanceIndex);
#endif
#ifdef DRAW
    p = uint(gl_DrawID);
#endif
    color = tint(p, v);
    precise vec4 at = (push.only != 0u && !keep(p)) || k / 3u >= triangles(p) ? vec4(0.0) : corner(p, v);
#ifdef BAD                                                           // instance p; the patches keep() leaves out get a position that is no number
    if (push.across == 0u) return;
    if (gl_VertexIndex < 4 && (push.only >> 16) != 0u) at = corner(p, uint[4](0u, 4u, 20u, 24u)[gl_VertexIndex]);   // a strip of 4 vertices
    if (!keep(p)) {
        const float nan = uintBitsToFloat(0x7fc00000u), minus = uintBitsToFloat(0xffc00000u), inf = uintBitsToFloat(0x7f800000u);
        const uint kind = push.only >> 8 & 255u;
        at = kind == 0u ? vec4(0.0) : kind == 1u ? vec4(nan) : kind == 2u ? vec4(minus) : kind == 3u ? vec4(at.xyz, nan) : kind == 4u ? vec4(nan, at.yzw) :
             kind == 5u ? vec4(at.xy, nan, at.w) : vec4(inf, inf, inf, inf);
    }
#endif
    gl_Position = at;
}
