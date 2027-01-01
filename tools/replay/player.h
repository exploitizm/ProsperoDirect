// Plays a cooked capture (cooked.h) through pdirect_nvn2, on the PC and on the console alike.
#pragma once
#include "cooked.h"
#include "pdpack.h"

typedef struct {
    uint64_t done, program, memory;                                      // draws and dispatches so far; of the last one; the target's memory in the game
    uint32_t spot, target, width, height, format, level, layer, x, y, w, h, texel_bytes;   // target: 8 is depth; x, y, w, h: the box in the target
} PlayerSpot;
typedef struct {
    void *ctx;
    int64_t (*read)(void *ctx, void *to, uint64_t bytes);                // the next bytes of the cooked file
    void (*say)(void *ctx, const char *line);
    void (*image)(void *ctx, uint64_t frame, uint32_t format, uint32_t w, uint32_t h, const void *texels);   // may be NULL: each presented picture
    // May be NULL. The pack has no such shader; a stand-in may go to out, returning 1. task: the program has a task stage.
    int (*missing)(void *ctx, const uint8_t key[32], int stage, const PdirectNvn2Variant *v, int task, PdirectNvn2Shader *out);
    uint64_t (*now)(void);                                               // ns
    int present;                                                         // also show the pictures
    uint32_t trace;                                                      // so many submissions are waited for one by one and logged
    uint32_t step; uint64_t step_from;                                   // PdirectNvn2Config's
    void (*pass)(void *ctx, uint32_t pass, int target, uint32_t format, uint32_t w, uint32_t h, const void *texels, uint64_t bytes);   // may be NULL: each target of
                                                                         // each pass of frame pass_frame, 8 for depth. Slow, and depth only with no_htile
    uint64_t pass_frame;
    uint32_t look_pass;                                                  // after this pass, their first layer also goes to pass() as pass 900 and on
    const uint32_t *look;                                                // up to 8 texture indices, ended by 0: with pass, how much of each level is not zero
    int pixel, pixel_x, pixel_y;                                         // with step: name each draw of frame pass_frame that changes this texel of a large target
    // With step: small boxes of the picture, x, y, w, h in 3840x2160, ended by w 0. After each draw of frame pass_frame they are looked up, scaled, in every
    // target at least 800 wide, depth too (with no_htile), and spot() gets each box that is not as it was.
    const uint32_t (*spots)[4];
    void (*spot)(void *ctx, const PlayerSpot *at, const void *texels, uint64_t bytes);
    uint32_t spots_of[2];                                                // the part of the picture the game fills, from its top left corner; 0: all. Smaller images show that part
    int spots_after;                                                     // instead: after each presented picture, in every image at least 1600 wide. Draws run as always
    int no_htile;
    int like_game;                                                               // 1: all that follow; 2 gpu_upload, 4 astc_bc1, 8 drop_pages, 16 copy_uniforms, 32 write_back (not in 1): as a running game has them
    int rbplus, keep_l2, cull;                                                   // PdirectNvn2Config's; cull needs a pack made with prep_shaders.py --cull
    int empties;                                                         // when a frame ends, name the textures whose images hold only zeros
    int no_mesh;                                                         // leave out draws with mesh shaders: for finding faults
    int spans;                                                           // time each pass and dispatch on the GPU, for player_spans; 2: split passes by program
    int overlap;                                                         // do not wait for the GPU before memory changes: only for timing
} PlayerHost;
typedef struct {
    uint64_t left_out;                                                  // by no_mesh, in the whole capture
    uint64_t frames, submits, missing, failed;                           // failed: calls that returned an error
    uint64_t load_ns, frame_ns, record_ns, memory_ns, wait_ns, gpu_ns, gpu_span_ns, draws;   // frame_ns and on: of the last player_play
    PdirectNvn2Stats stats;
} PlayerResult;

typedef struct Player Player;
PdirectConfig player_config(uint32_t flags);                             // for the device
// pack: a .pdpack file in memory, which must stay; NULL: no shaders. Reads and sets up all that comes before the first submission.
Player *player_open(PdirectDevice *d, const PlayerHost *h, const void *pack, uint64_t pack_bytes);
int player_play(Player *p, uint32_t from_frame, uint32_t frames);        // of the capture's frames, in order; 0: a submission failed
// From the next player_play on, pdirect_nvn2_set_steps after each draw or dispatch, counted from the start of that play. every 0: none.
void player_steps(Player *p, uint32_t every, uint64_t from, uint64_t until, int how);
uint64_t player_guest(Player *p, uint64_t guest, void *to, uint64_t bytes);   // waits for the GPU, then reads the game's memory; how much there was
void player_no_images(Player *p);                                        // from here on
uint32_t player_frames(const Player *p);
void player_result(Player *p, PlayerResult *out);
void player_spans(Player *p);                                            // says the GPU time by pass and program, a frame of the last player_play
void player_close(Player *p);
