// Plays a cooked capture on the PC. The software GPU here checks addresses and packets but cannot run compiled shaders, so draws and
// dispatches are recorded and checked, not executed: pictures come from the console.
//   pdirect_replay COOKED [--shaders PACK.pdpack] [--list-shaders OUT.txt] [--from N] [--frames N] [--loops N] [--likegame PARTS] [--check] [--passes DIR]
// --passes: the commands of each render pass of the first frame, with all that came since the pass before, as DIR/p<pass>.pm4 for pm4dump
// --empties: names the textures whose images hold only zeros after each frame (targets are among them: nothing is drawn here)
// --look: also how many bytes of each level of a texture are not 0 after each pass
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#include "../../src/platform/host.h"
#include "../../src/platform/platform.h"
#include "pdirect/agcsh.h"
#include "player.h"
#include "sha256.h"

// ---- the list of shaders a capture needs, for prep_shaders.py ----

typedef struct { uint8_t key[32]; int stage, task; PdirectNvn2Variant v; } Wanted;
static Wanted *wanted;
static size_t wanted_count, wanted_cap;
static int listing;
static uint8_t stand_in[1024];                                           // a task shader that does nothing: a missing one would hide the mesh stage
static size_t stand_in_bytes;

static size_t build_dummy_task_agcsh(uint8_t *buf, size_t cap) {
    const uint32_t sec_count = 4u;
    const uint32_t off_code = 256u;
    const uint32_t code_size = 16u;
    const uint32_t off_prog = off_code + code_size;
    const uint32_t off_regs = off_prog + (uint32_t)sizeof(PdirectShProgram);
    const PdirectShReg regs[] = {
        {PDIRECT_REG_SH, PDIRECT_REGK_CODE_LO, 0, 0x20cu, 0u, 0xffffffffu},    // COMPUTE_PGM_LO
        {PDIRECT_REG_SH, PDIRECT_REGK_CODE_HI, 0, 0x20du, 0u, 0x000000ffu},    // COMPUTE_PGM_HI
        {PDIRECT_REG_SH, PDIRECT_REGK_LITERAL, 0, 0x212u, 0x000c0000u, 0xffffffffu}, // COMPUTE_PGM_RSRC1
        {PDIRECT_REG_SH, PDIRECT_REGK_LITERAL, 0, 0x213u, 3u << 1, 0xffffffffu}, // COMPUTE_PGM_RSRC2 (3 user SGPRs)
        {PDIRECT_REG_SH, PDIRECT_REGK_LITERAL, 0, 0x207u, 32u, 0xffffffffu},   // COMPUTE_NUM_THREAD_X
        {PDIRECT_REG_SH, PDIRECT_REGK_LITERAL, 0, 0x208u, 1u, 0xffffffffu},    // COMPUTE_NUM_THREAD_Y
        {PDIRECT_REG_SH, PDIRECT_REGK_LITERAL, 0, 0x209u, 1u, 0xffffffffu},    // COMPUTE_NUM_THREAD_Z
    };
    const PdirectShUserSgpr us[] = {
        {PDIRECT_US_TASK_RINGS, 0, 0, 2, 0},
        {PDIRECT_US_TASK_RING_ENTRY, 0, 2, 1, 0},
    };
    const uint32_t regs_size = (uint32_t)sizeof regs;
    const uint32_t off_us = off_regs + regs_size;
    const uint32_t us_size = (uint32_t)sizeof us;
    const uint32_t total = off_us + us_size;
    if (total > cap) return 0;
    memset(buf, 0, total);
    PdirectShHeader hdr = {
        .magic = PDIRECT_SH_MAGIC, .major = PDIRECT_SH_MAJOR, .minor = PDIRECT_SH_MINOR,
        .file_size = total, .crc32 = 0,
        .chip = PDIRECT_SH_CHIP_GFX1013, .isa_flags = PDIRECT_ISA_ALL, .address32_hi = 2u,
        .api_stage = PDIRECT_API_TASK, .hw_stage = PDIRECT_HW_CS, .wave_size = 32u,
        .section_count = sec_count,
    };
    PdirectShSection secs[4] = {
        {PDIRECT_SEC_CODE, off_code, code_size, 0},
        {PDIRECT_SEC_PROGRAM, off_prog, (uint32_t)sizeof(PdirectShProgram), 0},
        {PDIRECT_SEC_REGS, off_regs, regs_size, 0},
        {PDIRECT_SEC_USER_SGPRS, off_us, us_size, 0},
    };
    PdirectShProgram prog = {
        .code_size = code_size, .const_size = 0,
        .sgprs = 8, .vgprs = 4, .user_sgpr_count = 3, .user_data_reg = 0x240u,
        .lds_bytes = 0, .scratch_bytes_per_wave = 0,
        .workgroup = {32, 1, 1}, .payload_bytes = 16,
    };
    const uint32_t code[4] = {0xbf810000u, 0xbf800000u, 0xbf800000u, 0xbf800000u};
    memcpy(buf, &hdr, sizeof hdr);
    memcpy(buf + sizeof hdr, secs, sizeof secs);
    memcpy(buf + off_code, code, sizeof code);
    memcpy(buf + off_prog, &prog, sizeof prog);
    memcpy(buf + off_regs, regs, sizeof regs);
    memcpy(buf + off_us, us, sizeof us);
    hdr.crc32 = pdirect_sh_crc(buf, total);
    memcpy(buf, &hdr, sizeof hdr);
    return total;
}

static int missing(void *ctx, const uint8_t key[32], int stage, const PdirectNvn2Variant *v, int task, PdirectNvn2Shader *out) {
    (void)ctx;
    size_t i = 0;
    while (i < wanted_count && (wanted[i].stage != stage || wanted[i].v.color_format != v->color_format || wanted[i].v.instance_rate != v->instance_rate ||
                                wanted[i].v.alpha_func != v->alpha_func || memcmp(wanted[i].key, key, 32))) i++;
    if (i == wanted_count) {
        if (wanted_count == wanted_cap) {
            wanted_cap = wanted_cap ? wanted_cap * 2 : 256;
            if (!(wanted = realloc(wanted, wanted_cap * sizeof *wanted))) abort();
        }
        memcpy(wanted[i].key, key, 32), wanted[i].stage = stage, wanted[i].v = *v, wanted[i].task = 0, wanted_count++;
        char hex[65];
        pdirect_sha256_hex(key, hex);
        if (!listing) printf("missing shader %s, stage %d, colour 0x%x, instance 0x%x, alpha %u\n", hex, stage, v->color_format, v->instance_rate, v->alpha_func);
    }
    wanted[i].task |= stage == PDIRECT_NVN2_STAGE_MESH && task;
    if (!listing || stage != PDIRECT_NVN2_STAGE_TASK) return 0;
    *out = (PdirectNvn2Shader){.agcsh = stand_in, .size = stand_in_bytes};
    return 1;
}
static int write_list(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return 0;
    for (size_t i = 0; i < wanted_count; i++) {
        const Wanted *w = &wanted[i];
        char hex[65];
        const char *stage = w->stage == PDIRECT_NVN2_STAGE_VS ? "vs" : w->stage == PDIRECT_NVN2_STAGE_FS ? "fs" : w->stage == PDIRECT_NVN2_STAGE_CS ? "cs" : w->stage == PDIRECT_NVN2_STAGE_TASK ? "task" : "mesh";
        pdirect_sha256_hex(w->key, hex);
        fprintf(f, "%s %s 0x%x 0x%x %u %d\n", hex, stage, w->v.color_format, w->v.instance_rate, w->v.alpha_func, w->task);
    }
    printf("%zu shader variants listed\n", wanted_count);
    return !fclose(f);
}

// ---- the player's host ----

static int64_t from_file(void *ctx, void *to, uint64_t bytes) { return (int64_t)fread(to, 1, bytes, ctx); }
static void line(void *ctx, const char *text) { (void)ctx, puts(text), fflush(stdout); }

static const char *passes;
static int empties, spans, keep_l2, cull, rbplus;
static uint32_t look[9], looks;
static void open_stream(uint32_t n) {
    char path[512];
    snprintf(path, sizeof path, "%s/p%03u.pm4", passes, n);
    if (host_gpu.stream_fd > 0) close(host_gpu.stream_fd);
    host_gpu.stream_fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
}
static void pass(void *ctx, uint32_t n, int target, uint32_t format, uint32_t w, uint32_t h, const void *texels, uint64_t bytes) {
    static uint32_t open_for;
    (void)ctx;
    if (n >= 900) {
        char path[512];
        snprintf(path, sizeof path, "%s/p%03ut%d.raw", passes, n, target);
        FILE *f = fopen(path, "wb");
        if (f) fwrite((const uint32_t[]){format, w, h, 0}, 4, 4, f), fwrite(texels, 1, bytes, f), fclose(f);
        return;
    }
    if (n + 1 > open_for) open_stream(open_for = n + 1);
}

int main(int argc, char **argv) {
    const char *pack_path = NULL, *list_path = NULL;
    uint32_t from = 0, frames = UINT32_MAX, loops = 1, flags = 0, like_game = 0;
    if (argc < 2) return fprintf(stderr, "usage: pdirect_replay COOKED [--shaders PACK] [--list-shaders OUT] [--from N] [--frames N] [--loops N] [--check] [--empties] [--spans] [--keep-l2] [--cull] [--rbplus] [--passes DIR [--look TEXTURE]...]\n"), 2;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "--check")) { flags |= PDIRECT_CHECK; continue; }
        if (!strcmp(a, "--empties")) { empties = 1; continue; }
        if (!strcmp(a, "--spans")) { spans = 1; continue; }
        if (!strcmp(a, "--spans2")) { spans = 2; continue; }
        if (!strcmp(a, "--keep-l2")) { keep_l2 = 1; continue; }
        if (!strcmp(a, "--cull")) { cull = 1; continue; }
        if (!strcmp(a, "--rbplus")) { rbplus = 1; continue; }
        if (!strcmp(a, "--shaders")) pack_path = v;
        else if (!strcmp(a, "--list-shaders")) list_path = v;
        else if (!strcmp(a, "--passes")) passes = v;
        else if (!strcmp(a, "--look")) { if (looks < 8) look[looks++] = (uint32_t)strtoul(v, NULL, 0); }
        else if (!strcmp(a, "--from")) from = (uint32_t)strtoul(v, NULL, 0);
        else if (!strcmp(a, "--frames")) frames = (uint32_t)strtoul(v, NULL, 0);
        else if (!strcmp(a, "--likegame")) like_game = (uint32_t)strtoul(v, NULL, 0);
        else if (!strcmp(a, "--loops")) loops = (uint32_t)strtoul(v, NULL, 0);
        else return fprintf(stderr, "unknown option %s\n", a), 2;
        i++;
    }
    FILE *f = fopen(argv[1], "rb"), *g = pack_path ? fopen(pack_path, "rb") : NULL;
    if (!f || (pack_path && !g)) return fprintf(stderr, "cannot open the files\n"), 1;
    uint8_t *pack = NULL;
    long pack_bytes = 0;
    if (g) {
        fseek(g, 0, SEEK_END), pack_bytes = ftell(g), rewind(g);
        pack = malloc((size_t)pack_bytes);
        if (!pack || fread(pack, 1, (size_t)pack_bytes, g) != (size_t)pack_bytes) return 1;
        fclose(g);
    }
    listing = list_path != NULL, stand_in_bytes = build_dummy_task_agcsh(stand_in, sizeof stand_in);
    host_gpu.skip_draws = 1;
    if (passes) open_stream(0);
    static PdirectDevice d;
    const PdirectConfig cfg = player_config(flags | PDIRECT_NO_SUSPEND);
    PdirectResult r = pdirect_open(&d, &cfg);
    if (r) return fprintf(stderr, "pdirect_open: %s\n", d.error), 1;
    Player *p = player_open(&d, &(PlayerHost){.ctx = f, .read = from_file, .say = line, .missing = missing, .now = plat_now_ns, .empties = empties, .spans = spans, .keep_l2 = keep_l2, .cull = cull, .rbplus = rbplus, .like_game = (int)like_game, .pass = passes ? pass : NULL, .look = look[0] ? look : NULL, .look_pass = 90, .no_htile = passes != NULL}, pack, (uint64_t)pack_bytes);
    int ok = p != NULL;
    if (p) {
        PlayerResult q;
        PdirectMemStats m;
        player_result(p, &q);
        pdirect_mem_stats(&d, PDIRECT_HEAP_COUNT_, &m);
        printf("loaded in %.1f s: %u frames, %.0f MiB live, %.0f mapped, %llu errors\n", (double)q.load_ns / 1e9, player_frames(p), (double)m.live_bytes / 1048576, (double)m.mapped_bytes / 1048576, (unsigned long long)q.failed);
        fflush(stdout);
        if (from >= player_frames(p)) from = 0;
        if (frames > player_frames(p) - from) frames = player_frames(p) - from;
        for (uint32_t i = 0; ok && i < loops; i++) {
            ok = player_play(p, from, frames);
            player_result(p, &q), pdirect_mem_stats(&d, PDIRECT_HEAP_COUNT_, &m);
            const PdirectNvn2Stats *s = &q.stats;
            printf("loop %u: %.2f s, %llu draws, record %.2f us a draw, memory %.0f ms, %.0f MiB live, %.0f mapped\n", i, (double)q.frame_ns / 1e9, (unsigned long long)q.draws,
                   q.draws ? (double)q.record_ns / 1e3 / (double)q.draws : 0, (double)q.memory_ns / 1e6, (double)m.live_bytes / 1048576, (double)m.mapped_bytes / 1048576);
            printf("  in all %llu draws, %llu dispatches, %llu clears; skipped %llu draws, %llu dispatches, %llu other; %llu missing shaders, %llu errors, %u submissions checked\n", (unsigned long long)s->draws,
                   (unsigned long long)s->dispatches, (unsigned long long)s->clears, (unsigned long long)s->skipped_draws, (unsigned long long)s->skipped_dispatches, (unsigned long long)s->skipped_ops,
                   (unsigned long long)q.missing, (unsigned long long)q.failed, d.stats.checks);
            printf("  %llu shaders, %llu pipelines, %llu images, %llu uploads of %llu MiB, resolving %.0f ms\n", (unsigned long long)s->shaders, (unsigned long long)s->pipelines, (unsigned long long)s->images,
                   (unsigned long long)s->uploads, (unsigned long long)(s->upload_bytes >> 20), (double)s->resolve_ns / 1e6);
            printf("  of new things: hash %.0f, opacity %.0f, upload %.0f, untiling %.0f, shaders %.0f ms\n", (double)s->hash_ns / 1e6, (double)s->opaque_ns / 1e6, (double)s->upload_ns / 1e6, (double)s->untile_ns / 1e6, (double)s->shader_ns / 1e6);
            printf("  %llu draws put out two quads at once\n", (unsigned long long)host_gpu.rbplus_draws);
            printf("  %llu full barriers, %llu emptied L2; %llu draws with a culling shader; %llu command dwords\n", (unsigned long long)s->barriers, (unsigned long long)s->l2_drops,
                   (unsigned long long)s->cull_draws, (unsigned long long)s->dwords);
            printf("  %llu table bytes, %llu copies of uniform buffers (%llu bytes), %llu bytes of vertices, %llu parts\n", (unsigned long long)s->table_bytes, (unsigned long long)s->uniform_copies, (unsigned long long)s->uniform_bytes,
                   (unsigned long long)s->vertex_bytes, (unsigned long long)s->parts);
            if (spans && i + 1 == loops) player_spans(p);
            fflush(stdout);
            if (!listing && (s->skipped_draws || s->skipped_dispatches || s->skipped_ops || q.missing || q.failed)) ok = 0;
        }
        if (list_path && !write_list(list_path)) ok = 0;
    }
    player_close(p);
    pdirect_close(&d);
    fclose(f), free(pack), free(wanted);
    return !ok;
}
