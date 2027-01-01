#pragma once
#include <stddef.h>
#include <stdint.h>

#include "../pm4/pm4.h"

typedef struct { uint64_t vertices, triangles, culled, pixels; } HostDraw;
// Whether a draw with the state s puts out two quads at once (RB+); -1 and a reason if its export registers do not fit together.
int host_exports(const Pm4State *s, char *err, size_t errn);
// Runs one draw with the state s. indices: 16-bit, or 0 for a draw without an index buffer. 0 and a reason if it cannot.
// Runs a dispatch if its shader is one of shaders/copy_*.s, which this GPU knows all instructions of. 1 done, -1 another shader, 0 error.
int host_dispatch(const Pm4State *s, const uint32_t groups[3], uint64_t *texels, char *err, size_t errn);
extern int (*host_compute)(const Pm4State *s, const uint32_t groups[3]);     // tests: runs such another shader; 0 if it does not
int host_draw(const Pm4State *s, uint32_t count, uint64_t indices, HostDraw *out, char *err, size_t errn);
