// Game-free standalone example of pdirect_nvn2: builds a multi-pass scene purely as an NVN2 op log
// (HTILE depth clear, colour clear, indexed textured quad via global heaps + UBO, depth-rejected
// background quad, alpha-blended scissored foreground quad via QUADS emulation) and verifies the
// rendered pixels on both PC and PS5. Uses only public L1 + L2 headers.
#pragma once
#include "pdirect/nvn2.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t width, height;
    uint32_t pixels_checked, pixels_wrong;
    uint32_t passes, pass_draws, steps;    // only when watched
    PdirectNvn2Span span[8]; uint32_t spans; // the same: GPU time of the clears and the pass
    uint32_t needed;                       // 64 KiB pages that the GPU was given access to, when asked for
    uint32_t cull_asked;                   // vertex shaders that were asked to cull
    PdirectNvn2Stats stats;
    char error[160];
} Nvn2SceneResult;

// Runs the scene on an already-opened PdirectDevice.
// present: 1 to also present the finished colour target via pdirect_nvn2_present (requires pdirect_display_open).
// save_rgba: optional buffer of width * height * 4 bytes to receive the RGBA8 readback.
// watch: 8 to have the checkerboard as ASTC that the GPU decodes right before the draw, in memory it gets access to when it is needed;
// 4 to turn on PdirectNvn2Config.rbplus, 2 to turn on PdirectNvn2Config.keep_l2 and .cull, which must not change the picture; 1 to wait for every pass and every draw and count them (PdirectNvn2Host.passed, .stepped and .timed).
// Returns 1 on success (0 pixels wrong, 0 skipped ops/draws), 0 on failure.
extern PdirectNvn2 *nvn2_scene_adapter;    // the one at work, for tests
int nvn2_scene_run(PdirectDevice *d, uint32_t width, uint32_t height, int present, int watch, uint8_t *save_rgba, Nvn2SceneResult *out);

#ifdef __cplusplus
}
#endif
