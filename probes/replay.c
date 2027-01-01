// M6: plays a cooked capture (tools/replay) that lies in /data/pagc as capture.cooked, with its shaders in capture.pdpack.
//   pictures:N   the next replay saves every Nth picture as f<number>.raw: format, width, height, 0, then the texels
//   sums         the next replay prints a checksum of every picture of every round, and keeps a piece of each:
//   cropat:N     its corner, x * 10000 + y; cropsize:N: its size, w * 10000 + h. All pieces go to crops.raw, each behind a CropHead
//   memat:N      after each round, keep mempages:M pages of 64 KiB of the game's memory from address N << 16 on: guest.raw, round after round
//   leaveout:N   with frames: rounds 0 and 1 are normal, then each round leaves out one draw, N first and then the next ones; every sixth round is normal.
//                Nothing waits, so a fault that depends on timing stays. With sums, look at each round's cropped piece
//   narrow:S     instead of rounds of frames, the next replay plays the first frame again and again and searches, for S seconds at most, for the draws
//                between which the GPU must wait for the piece of cropat and cropsize to come out as when it waits after every draw. Needs sums
//   stepping:N   the next replay waits after every N draws and names the one the GPU does not end; stepfrom:N: only from draw N on
//   passes:N     the next replay saves every target after every pass of frame N as p<pass>t<target>.raw, depth as t8
//   pixel:N     with stepping:1, the next replay names each draw of the first frame that changes texel N / 10000, N % 10000 of a large target
//   spotat:N     with stepping:1, the next replay saves what each draw of the first frame does to a box of the picture, in every target, depth too: its
//   spotsize:N   corner, x * 10000 + y, then its size, w * 10000 + h; up to 7 boxes. All go to spots.raw, each a PlayerSpot, then its texels
//   spotsof:N    the game fills only the top left part of the picture, w * 10000 + h: smaller images show that part
//   spotsafter   the boxes are looked up after every picture instead, in every image at least 1600 wide, and the draws run as always
//   look:T       with passes: how many bytes of each level of texture T are not 0 after each pass (up to 8 of them)
//   nohtile      the next replay does without the depth unit's compression
//   spans        the next replay times each pass and dispatch on the GPU and lists them after the last round; spans:2 splits passes by program
//   keepl2       the next replay keeps the L2 cache at barriers that do not need it emptied (PdirectNvn2Config.keep_l2)
//   cull         the next replay uses the vertex shaders of the pack that drop triangles nobody sees (PdirectNvn2Config.cull)
//   rbplus       the next replay puts out up to twice the pixels per clock (PdirectNvn2Config.rbplus)
//   likegame     the next replay uploads by the GPU, makes BC1 and drops pages as a running game does
//   nomesh       the next replay leaves out draws with mesh shaders
//   unchecked    from here on, submissions are not checked: for timing
//   frames:N     the next replay plays only the first N frames
//   replay:N     plays all frames N times; in the first round it saves the pictures
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../tools/replay/player.h"
#include "rig.h"

static uint32_t picture_every, step_count, step_start, frame_count, round_now;
static struct { uint32_t x, y, w, h; int on; uint8_t *at; size_t used, cap; } crop;
typedef struct { uint32_t frame, round, x, y, w, h; uint64_t sum; } CropHead;
int step_sums(uint32_t arg) { return (void)arg, crop.on = 1; }
int step_cropat(uint32_t at) { return crop.x = at / 10000, crop.y = at % 10000, 1; }
int step_cropsize(uint32_t size) { return crop.w = size / 10000, crop.h = size % 10000, 1; }
static int like_game, spans, keep_l2, cull, rbplus, no_mesh, no_htile, pass_frame = -1;
int step_nohtile(uint32_t arg) { return (void)arg, no_htile = 1; }
static int pixel, pixel_x, pixel_y;
int step_pixel(uint32_t arg) { return pixel_x = (int)(arg / 10000), pixel_y = (int)(arg % 10000), pass_frame = pass_frame < 0 ? 0 : pass_frame, no_htile = 1, pixel = 1; }
static uint32_t spots[8][4], spot_count, spot_said;
static struct { uint8_t *at; size_t used, cap; } changes;
static int spots_after;
static uint32_t spots_of[2];
int step_spotsof(uint32_t size) { return spots_of[0] = size / 10000, spots_of[1] = size % 10000, spots_of[0] && spots_of[1]; }
int step_spotsafter(uint32_t arg) { return (void)arg, spots_after = 1; }
int step_spotat(uint32_t at) { return spot_count < 7 && (spots[spot_count][0] = at / 10000, spots[spot_count][1] = at % 10000, 1); }
int step_spotsize(uint32_t size) {
    if (spot_count == 7 || !(size / 10000) || !(size % 10000)) return 0;
    return spots[spot_count][2] = size / 10000, spots[spot_count++][3] = size % 10000, pass_frame = pass_frame < 0 ? 0 : pass_frame, no_htile = 1;
}
static void spot(void *ctx, const PlayerSpot *s, const void *texels, uint64_t bytes) {
    (void)ctx;
    if (changes.used + sizeof *s + bytes > changes.cap) {
        const size_t cap = changes.cap * 2 + sizeof *s + bytes;
        uint8_t *m = cap <= 256u << 20 ? realloc(changes.at, cap) : NULL;
        if (!m) return;
        changes.at = m, changes.cap = cap;
    }
    memcpy(changes.at + changes.used, s, sizeof *s), memcpy(changes.at + changes.used + sizeof *s, texels, bytes), changes.used += sizeof *s + bytes;
    if (spot_said++ < 400) say("  spot %u: %llu, program %llu, target %u %ux%u", s->spot, (unsigned long long)s->done, (unsigned long long)s->program, s->target, s->width, s->height);
}
static uint32_t look[9];
int step_look(uint32_t texture) {
    for (int i = 0; i < 8; i++)
        if (!look[i]) return look[i] = texture, 1;
    return 0;
}
int step_passes(uint32_t frame) { return pass_frame = (int)frame, no_htile = 1; }
int step_spans(uint32_t arg) { return spans = arg > 1 ? 2 : 1; }
int step_keepl2(uint32_t on) { return keep_l2 = on != 0, 1; }
int step_cull(uint32_t on) { return cull = on != 0, 1; }
int step_rbplus(uint32_t on) { return rbplus = on != 0, 1; }
int step_likegame(uint32_t parts) { return like_game = (int)parts, 1; }
int step_nomesh(uint32_t arg) { return (void)arg, no_mesh = 1; }
int step_stepping(uint32_t every) { return step_count = every, 1; }
int step_stepfrom(uint32_t first) { return step_start = first, 1; }
int step_frames(uint32_t n) { return frame_count = n, 1; }
int step_pictures(uint32_t every) { return picture_every = every, 1; }
int step_unchecked(uint32_t arg) { return (void)arg, setup.flags &= ~(uint32_t)PDIRECT_CHECK, 1; }

static uint32_t keep_at, keep_pages;
int step_memat(uint32_t page) { return keep_at = page, page > 0; }
int step_mempages(uint32_t n) { return keep_pages = n, n > 0 && n <= 256; }
static uint32_t leave_from, cut_to;
int step_cutto(uint32_t draw) { return cut_to = draw, draw > 0; }
int step_leaveout(uint32_t draw) { return leave_from = draw, draw > 0; }
static uint32_t narrow_seconds;
int step_narrow(uint32_t seconds) { return narrow_seconds = seconds, seconds > 0; }

static int64_t from_file(void *ctx, void *to, uint64_t n) { return setup.read(*(int *)ctx, to, n); }
static void line(void *ctx, const char *text) { (void)ctx, say("%s", text); }
static uint32_t missing_said;
static int missing(void *ctx, const uint8_t key[32], int stage, const PdirectNvn2Variant *v, int task, PdirectNvn2Shader *out) {
    (void)ctx, (void)task, (void)out;
    if (missing_said++ < 10) say("  no shader %02x%02x%02x%02x, stage %d, colour 0x%x, instance 0x%x, alpha %u", key[0], key[1], key[2], key[3], stage, v->color_format, v->instance_rate, v->alpha_func);
    return 0;
}
uint64_t replay_sum(const void *data, size_t bytes) {                    // in four lanes, for speed; bytes: a multiple of 4
    const uint32_t *p = data;
    uint64_t s[4] = {1, 2, 3, 4};
    for (size_t i = 0; i < bytes / 4; i++) s[i & 3] = (s[i & 3] ^ p[i]) * 0x100000001b3ull;
    return (((s[0] * 31 + s[1]) * 31 + s[2]) * 31 + s[3]) ^ bytes;
}
static void sum(uint32_t frame, uint32_t w, uint32_t h, const uint32_t *texels) {
    CropHead c = {frame, round_now, crop.x, crop.y, crop.w, crop.h, replay_sum(texels, (size_t)w * h * 4)};
    say("  sum %u %u %016llx", frame, round_now, (unsigned long long)c.sum);
    const size_t bytes = (size_t)c.w * c.h * 4;
    if (!bytes || c.x > w || c.y > h || c.w > w - c.x || c.h > h - c.y || crop.used + sizeof c + bytes > 64u << 20) return;
    if (crop.used + sizeof c + bytes > crop.cap) {
        const size_t cap = crop.cap * 2 + sizeof c + bytes;
        uint8_t *m = realloc(crop.at, cap);
        if (!m) return;
        crop.at = m, crop.cap = cap;
    }
    memcpy(crop.at + crop.used, &c, sizeof c), crop.used += sizeof c;
    for (uint32_t y = 0; y < c.h; y++, crop.used += c.w * 4) memcpy(crop.at + crop.used, texels + (size_t)(c.y + y) * w + c.x, c.w * 4);
}
static void picture(void *ctx, uint64_t frame, uint32_t format, uint32_t w, uint32_t h, const void *texels) {
    (void)ctx;
    static uint32_t n;
    if (crop.on && pdirect_format_info((uint8_t)format).bytes == 4) sum((uint32_t)frame, w, h, texels);
    if (round_now || !picture_every || n++ % picture_every) return;
    const size_t bytes = (size_t)w * h * 4;
    uint32_t *out = malloc(bytes + 16);
    if (!out || pdirect_format_info((uint8_t)format).bytes != 4) { say("  picture %llu: format %u not saved", (unsigned long long)frame, format), free(out); return; }
    out[0] = format, out[1] = w, out[2] = h, out[3] = 0;
    memcpy(out + 4, texels, bytes);
    char name[32];
    snprintf(name, sizeof name, "f%llu.raw", (unsigned long long)frame);
    if (!setup.save || !setup.save(name, out, bytes + 16)) say("  could not save %s", name);
    free(out);
}
static void pass(void *ctx, uint32_t n, int target, uint32_t format, uint32_t w, uint32_t h, const void *texels, uint64_t bytes) {
    (void)ctx;
    uint32_t *out = malloc(bytes + 16);
    if (!out) return;
    out[0] = format, out[1] = w, out[2] = h, out[3] = 0;
    memcpy(out + 4, texels, bytes);
    char name[32];
    snprintf(name, sizeof name, "p%03ut%d.raw", n, target);
    if (!setup.save || !setup.save(name, out, bytes + 16)) say("  could not save %s", name);
    free(out);
}
static void memory_line(const char *what) {
    PdirectMemStats m;
    pdirect_mem_stats(&d, PDIRECT_HEAP_COUNT_, &m);
    say("  %s: %llu MiB live, %llu mapped, peak %llu, %u page-table units", what, (unsigned long long)(m.live_bytes >> 20), (unsigned long long)(m.mapped_bytes >> 20), (unsigned long long)(m.peak_mapped_bytes >> 20), m.cpu_pt_units);
}

// ---- narrow ----

typedef struct { Player *p; uint64_t total, end; uint8_t *good, *bad; uint32_t rounds; int failed; } Narrow;
static const char *const HOW[] = {"wait", "submit", "barrier", "state"};
static uint8_t *piece(void) {                                            // a copy of the last one
    const size_t bytes = (size_t)crop.w * crop.h * 4;
    uint8_t *m = crop.used >= bytes && bytes ? malloc(bytes) : NULL;
    return m ? memcpy(m, crop.at + crop.used - bytes, bytes) : NULL;
}
static uint64_t apart(const uint8_t *a, const uint8_t *b) {
    uint64_t s = 0;
    for (size_t i = 0; i < (size_t)crop.w * crop.h * 4; i++) s += (uint64_t)abs(a[i] - b[i]);
    return s;
}
static int narrow_round(Narrow *q, uint32_t every, uint64_t from, uint64_t until, int how) {   // 1: as it should be, 0: not, -1: stop
    if (q->failed) return -1;
    if (q->bad && plat_now_ns() > q->end) return say("  out of time"), q->failed = 1, -1;
    round_now = q->rounds++;
    player_steps(q->p, every, from, until, how);
    if (!player_play(q->p, 0, 1)) return q->failed = 1, -1;
    uint8_t *now = piece();
    if (!now) return say("  no piece of the picture"), q->failed = 1, -1;
    int fine = -1;
    if (q->good && q->bad) {
        const uint64_t good = apart(now, q->good), bad = apart(now, q->bad);
        fine = good < bad;
        say("  round %u: %s %llu to %llu: %s (%llu from right, %llu from wrong)", round_now, every ? HOW[how] : "nothing", (unsigned long long)from, (unsigned long long)until, fine ? "RIGHT" : "wrong",
            (unsigned long long)good, (unsigned long long)bad);
    }
    free(now);
    return fine;
}
static int narrow(Player *p) {
    Narrow q = {.p = p, .end = plat_now_ns() + narrow_seconds * 1000000000ull};
    PlayerResult r;
    player_result(p, &r);
    const uint64_t before = r.stats.draws + r.stats.dispatches;
    narrow_round(&q, 0, 0, 0, 0);                                        // loads what it needs, not judged
    player_result(p, &r);
    q.total = r.stats.draws + r.stats.dispatches - before;
    narrow_round(&q, 1, 0, 0, PDIRECT_NVN2_STEP_WAIT), q.good = piece();
    narrow_round(&q, 0, 0, 0, 0), q.bad = piece();
    if (q.failed || !q.good || !q.bad) goto out;
    say("  %llu draws and dispatches a frame; right and wrong are %llu apart", (unsigned long long)q.total, (unsigned long long)apart(q.good, q.bad));
    if (!apart(q.good, q.bad)) { say("  waiting changes nothing here"); goto out; }
    narrow_round(&q, 0, 0, 0, 0);
    uint8_t *again = piece();                                            // a round like the wrong one: how far apart are two that should be the same?
    const uint64_t noise = again ? apart(again, q.bad) : ~0ull;
    free(again);
    if (noise > apart(q.good, q.bad) / 4) { say("  two rounds without waiting are %llu apart: right and wrong cannot be told from each other", (unsigned long long)noise), q.failed = 1; goto out; }
    uint64_t lo = 0, hi = q.total;                                       // waiting from lo on helps, from hi on does not
    int k = 0;
    while (hi - lo > 1 && (k = narrow_round(&q, 1, (lo + hi) / 2, 0, PDIRECT_NVN2_STEP_WAIT)) >= 0) *(k ? &lo : &hi) = (lo + hi) / 2;
    if (k < 0) goto out;
    say("  the last wait that helps is the one after %llu", (unsigned long long)lo);
    const uint64_t last = lo;
    if ((k = narrow_round(&q, 1, last, last, PDIRECT_NVN2_STEP_WAIT)) < 0) goto out;
    if (k) {
        lo = 0, hi = last;                                               // one wait after hi helps, after lo does not
        while (hi - lo > 1 && (k = narrow_round(&q, 1, (lo + hi) / 2, (lo + hi) / 2, PDIRECT_NVN2_STEP_WAIT)) >= 0) *(k ? &hi : &lo) = (lo + hi) / 2;
        if (k < 0) goto out;
        say("  alone, a wait helps from after %llu to after %llu", (unsigned long long)hi, (unsigned long long)last);
    } else say("  alone, it does not help");
    for (int how = PDIRECT_NVN2_STEP_SUBMIT; how <= PDIRECT_NVN2_STEP_STATE; how++) narrow_round(&q, 1, last, last, how);
    narrow_round(&q, 0, 0, 0, 0), narrow_round(&q, 1, last, last, PDIRECT_NVN2_STEP_WAIT);
    for (int how = PDIRECT_NVN2_STEP_SUBMIT; how <= PDIRECT_NVN2_STEP_STATE; how++) narrow_round(&q, 1, 0, 0, how);
out:
    player_steps(p, 0, 0, 0, 0);
    free(q.good), free(q.bad);
    return !q.failed;
}

int step_replay(uint32_t loops) {
    if (!setup.open) return say("  no files on this machine"), 0;
    if (replaying) return say("  once a process"), 0;
    int file = setup.open("capture.pdpack"), ok = 0;
    if (file < 0) return say("  capture.pdpack is not there"), 0;
    const uint64_t cap = 128u << 20;
    uint8_t *pack = malloc(cap);
    const int64_t pack_bytes = pack ? setup.read(file, pack, cap) : 0;
    setup.close(file);
    if (pack_bytes <= 0 || (file = setup.open("capture.cooked")) < 0) { free(pack); return say("  capture.cooked is not there"), 0; }
    const PdirectConfig cfg = player_config(setup.flags);
    TRY(pdirect_open(&d, &cfg));
    replaying = 1;
    memory_line("device open");
    Player *p = player_open(&d, &(PlayerHost){.ctx = &file, .read = from_file, .say = line, .image = picture_every || crop.on ? picture : NULL, .missing = missing, .trace = 12, .step = step_count, .step_from = step_start, .look = look[0] ? look : NULL, .look_pass = 70, .spans = spans, .keep_l2 = keep_l2, .cull = cull, .rbplus = rbplus, .like_game = like_game, .no_mesh = no_mesh, .no_htile = no_htile, .pass = pass_frame >= 0 && !pixel && !spot_count ? pass : NULL, .spots = spot_count ? (const uint32_t (*)[4])spots : NULL, .spot = spot, .spots_after = spots_after, .spots_of = {spots_of[0], spots_of[1]}, .pixel = pixel, .pixel_x = pixel_x, .pixel_y = pixel_y, .pass_frame = (uint64_t)pass_frame, .now = plat_now_ns}, pack, (uint64_t)pack_bytes);
    setup.close(file);
    memory_line("loaded");
    if (p) {
        PlayerResult r;
        player_result(p, &r);
        say("  %u frames loaded in %.1f s, %llu errors", player_frames(p), (double)r.load_ns / 1e9, (unsigned long long)r.failed);
        ok = 1;
        const uint32_t n = frame_count && frame_count < player_frames(p) ? frame_count : player_frames(p);
        uint8_t *kept = keep_at && keep_pages ? calloc(loops ? loops : 1, (size_t)keep_pages << 16) : NULL;
        if (narrow_seconds) ok = narrow(p), player_result(p, &r);
        else for (uint32_t i = 0; ok && i < (loops ? loops : 1); i++) {
            round_now = i;
            if (cut_to) {                                // every round leaves out one more, back from there: all before it stays as it was
                const uint32_t from = i < 2 || i >= cut_to + 2 ? 0 : cut_to + 2 - i;
                player_steps(p, from > 0, from, from ? cut_to : 0, PDIRECT_NVN2_STEP_LEAVE_OUT);
                say("  round %u leaves out draws %u to %u", i, from, cut_to);
            } else if (leave_from) {
                const uint32_t out = i < 2 || i % 6 == 1 ? 0 : leave_from + i - 2 - (i - 1) / 6;
                player_steps(p, out > 0, out, out, PDIRECT_NVN2_STEP_LEAVE_OUT);
                say("  round %u leaves out draw %u", i, out);
            }
            ok = player_play(p, 0, n);
            player_result(p, &r);
            if (i < 3 || i % 10 == 9 || i + 1 == loops || !ok) {
                say("  round %u: a frame %.2f ms: CPU record %.2f ms (%.3f us a draw), memory %.2f, waiting %.2f; GPU %.2f ms, start to end %.2f", i, (double)r.frame_ns / 1e6 / n, (double)r.record_ns / 1e6 / n,
                    r.draws ? (double)r.record_ns / 1e3 / (double)r.draws : 0, (double)r.memory_ns / 1e6 / n, (double)r.wait_ns / 1e6 / n, (double)r.gpu_ns / 1e6 / n, (double)r.gpu_span_ns / 1e6 / n);
                memory_line("memory");
            }
            if (kept && ok) {
                const uint64_t bytes = (uint64_t)keep_pages << 16;
                if (player_guest(p, (uint64_t)keep_at << 16, kept + bytes * i, bytes) != bytes) say("  round %u: the game has only a part of that memory", i);
            }
            if (!i && !crop.on) player_no_images(p);
            if (spans && i + 1 == loops) player_spans(p);
        }
        if (kept && (!setup.save || !setup.save("guest.raw", kept, ((uint64_t)keep_pages << 16) * (loops ? loops : 1)))) say("  could not save guest.raw");
        free(kept);
        if (changes.used && (!setup.save || !setup.save("spots.raw", changes.at, changes.used))) say("  could not save spots.raw");
        if (crop.used && (!setup.save || !setup.save("crops.raw", crop.at, crop.used))) say("  could not save crops.raw");
        say("  in all %llu frames, %llu draws, %llu dispatches, %llu clears; skipped %llu draws, %llu dispatches, %llu other; %llu missing shaders, %llu errors", (unsigned long long)r.frames, (unsigned long long)r.stats.draws,
            (unsigned long long)r.stats.dispatches, (unsigned long long)r.stats.clears, (unsigned long long)r.stats.skipped_draws, (unsigned long long)r.stats.skipped_dispatches, (unsigned long long)r.stats.skipped_ops,
            (unsigned long long)r.missing, (unsigned long long)r.failed);
        say("  %llu full barriers, %llu emptied L2; %llu draws with a culling shader", (unsigned long long)r.stats.barriers, (unsigned long long)r.stats.l2_drops, (unsigned long long)r.stats.cull_draws);
        if (r.left_out) say("  %llu mesh draws were left out", (unsigned long long)r.left_out);
        ok = ok && !r.left_out && !r.missing && !r.failed && !r.stats.skipped_draws && !r.stats.skipped_dispatches && !r.stats.skipped_ops;
    }
    if (ok || !p) player_close(p);                       // after an error the GPU may still use it all
    return ok;
}
