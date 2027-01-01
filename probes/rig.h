// What the probe files share.
#pragma once
#include "probes.h"
#include "../src/core/core.h"

extern PdirectDevice d;
extern ProbeSetup setup;
extern int replaying;                                // the device is open with the replay's configuration
extern PdirectMem scratch;                           // 1 MiB in the low heap
void say(const char *f, ...) __attribute__((format(printf, 1, 2)));
int start(uint32_t flags);                           // opens the device once; 0 if it cannot
#define TRY(e) do { PdirectResult r_ = (e); if (r_) { say("  %s:%d: %s: %s", __FILE__, __LINE__, pdirect_result_name(r_), d.error); return 0; } } while (0)

// probes/surfaces.c: the steps of M2
int step_texels(uint32_t arg);
int step_sample(uint32_t arg);
int step_targets(uint32_t arg);
int step_blend(uint32_t arg);
int step_depth(uint32_t arg);
int step_barriers(uint32_t arg);
int step_slots(uint32_t arg);
int step_varied(uint32_t arg);
int step_compute(uint32_t only);                      // probes/compute.c
int step_hazards(uint32_t only);                      // probes/shaders.c
int step_vfetch(uint32_t arg);
int step_culling(uint32_t only);
int step_indirect(uint32_t what);                     // probes/mesh.c
int step_multi(uint32_t rounds);
int step_restart(uint32_t arg);
int step_nan(uint32_t arg);
int step_mesh(uint32_t wave);
int step_tasks(uint32_t wave);
int load_compute(const char *name, PdirectPipeline *out);   // from mesh.bin
void bind_compute(PdirectCmd *c, const PdirectPipeline *p, uint64_t buffer, uint32_t bytes, const uint32_t *push, uint32_t n);
int step_sparse(uint32_t frames);
int step_memory(uint32_t seconds);                    // probes/memory.c
int step_replay(uint32_t loops);                      // probes/replay.c
int step_pictures(uint32_t every);
int step_unchecked(uint32_t arg);
int step_nomesh(uint32_t arg);
int step_spans(uint32_t arg);
int step_keepl2(uint32_t on);
int step_cull(uint32_t on);
int step_rbplus(uint32_t on);
int step_likegame(uint32_t on);
int step_sums(uint32_t arg);
int step_narrow(uint32_t seconds);
int step_leaveout(uint32_t draw);
int step_cutto(uint32_t draw);
int step_memat(uint32_t page);
int step_mempages(uint32_t n);
int step_spotat(uint32_t at);
int step_spotsafter(uint32_t arg);
int step_spotsof(uint32_t size);
int step_spotsize(uint32_t size);
int step_cropat(uint32_t at);
int step_cropsize(uint32_t size);
int step_frames(uint32_t n);
int step_nohtile(uint32_t arg);
int step_passes(uint32_t frame);
int step_look(uint32_t texture);
int step_pixel(uint32_t xy);
int step_stepping(uint32_t every);
int step_stepfrom(uint32_t first);
int step_acb(uint32_t what);                          // probes/acb.c
void surfaces_reset(void);                           // after the device was closed
