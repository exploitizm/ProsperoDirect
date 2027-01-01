// Three scenes on the core alone: a clear, one triangle, and gears. Shared by the host tests and the console title, and
// the shortest complete example of how to use pdirect.h.
#pragma once
#include "pdirect/pdirect.h"

typedef enum { DEMO_CLEAR, DEMO_TRIANGLE, DEMO_GEARS, DEMO_COUNT_ } DemoScene;
typedef struct { uint32_t first_index, index_count; int32_t base_vertex; } DemoMesh;
typedef struct {
    PdirectShaderCode tri_vs, gear_vs, color_ps;
    PdirectPipeline tri, gear;
    PdirectSurface color_surface, depth_surface;
    PdirectMem vertices, indices, depth, stamps; // stamps: 2 GPU timestamps for each frame slot
    uint32_t vertex_count, index_count, width, height;
    DemoMesh gear_mesh[3];
} Demo;

PdirectResult demo_init(Demo *m, PdirectDevice *d, uint32_t width, uint32_t height);
// Records and submits one frame into `color`. copies: how often the gears are drawn, to measure the cost of a draw.
// record_ns, if not NULL: CPU time spent recording draws.
PdirectResult demo_frame(Demo *m, PdirectDevice *d, DemoScene scene, uint64_t color, float seconds, uint32_t copies, int flip,
                         PdirectFence *fence, uint64_t *record_ns);
uint32_t demo_frame_dwords(uint32_t copies);
