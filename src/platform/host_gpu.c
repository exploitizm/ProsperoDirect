// A tiny software GPU for the host tests: it executes the packets the library submits, including the shaders' real machine
// code, one wave at a time. It knows only the instructions and states this repository uses and stops with a message at
// anything else, which is the point: a wrong encoding, register, descriptor or user SGPR shows up here and not as a
// console hang. Images are tiled as on the console. HTILE is modelled as far as fast clears go: a cleared tile keeps its old
// pixels until something draws there or expands it. Filtering is bilinear, on the mip that
// the sampler's lowest LOD names. It does NOT model timing, caches or hardware bugs.
//
// Encodings: AMD's public "RDNA 1.0 Instruction Set Architecture"; test vectors come from LLVM's assembler.
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "../pm4/pm4.h"
#include "../pm4/regs.h"
#include "host.h"
#include "host_gpu.h"
#include "pdirect/surface.h"
#include "texel.h"

typedef struct { float pos[4], param[4][4]; int pos_done; } Vertex;
typedef struct {
    uint32_t s[128], v[64][64], m0;                 // s[106..107] = VCC, s[126..127] = EXEC
    uint64_t exec;
    int scc;
} Wave;

static jmp_buf stop;
static char *err_text;
static size_t err_size;
_Noreturn static void die(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_text, err_size, fmt, ap);
    va_end(ap);
    longjmp(stop, 1);
}
static void *mem(uint64_t gpu, uint64_t size) {
    void *p = host_shader(gpu, size);
    if (!p) die("GPU access to unmapped 0x%llx + 0x%llx", (unsigned long long)gpu, (unsigned long long)size);
    return p;
}
static float f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// ---- images ----

typedef struct { PdirectSurface s; uint64_t gpu; uint32_t turn; uint8_t format; int plane, htile; uint32_t mip, layer; } Image;
typedef struct { uint8_t bytes, block; uint16_t image; uint8_t cb, number, swap, db, border, flags; uint16_t swizzle; } Format;
enum { TARGET = 1, BLEND = 2, DEPTH = 4, STENCIL = 8, NO_ALPHA = 16, Z_TILED = 24 };
static const Format FORMAT[] = {
    {0},
#define F(name, ...) {__VA_ARGS__},
#include "../core/formats.inc"
#undef F
};

static uint8_t *texel(const Image *m, uint32_t mip, uint32_t x, uint32_t y, uint32_t layer, uint32_t sample) {
    return mem(m->gpu + (pdirect_surface_offset(&m->s, m->plane, mip, x, y, layer, sample) ^ m->turn), 1u << m->s.plane[m->plane].bytes_log2);
}
// The word for a pixel's 8 x 8 tile. Not where the console keeps it, but one word a tile within the same slice.
static uint32_t *htile(const Image *m, uint32_t mip, uint32_t x, uint32_t y, uint32_t layer) {
    uint64_t at = 0;
    for (uint32_t i = 0; i < mip; i++) at += (uint64_t)(((m->s.desc.width >> i) + 7) / 8 + 1) * (((m->s.desc.height >> i) + 7) / 8 + 1);
    at += (uint64_t)(y / 8) * (((m->s.desc.width >> mip) + 7) / 8) + x / 8;
    if (at * 4 >= m->s.htile_slice_bytes) die("HTILE of mip %u", mip);
    return mem(m->gpu + m->s.htile_offset + layer * m->s.htile_slice_bytes + at * 4, 4);
}
static uint32_t cleared(const Image *m, uint32_t word) { return m->plane ? 0 : word >> 31 ? u32(1) : 0; }

static void image_of(Image *m, uint8_t format, PdirectSurfaceType type, uint32_t w, uint32_t h, uint32_t depth, uint32_t mips, uint32_t samples, int with_htile) {
    PdirectSurfaceDesc d = {.format = format, .type = (uint8_t)type, .mips = (uint8_t)mips, .samples = (uint8_t)samples, .width = w, .height = h, .depth = depth, .htile = (uint8_t)with_htile};
    if (!pdirect_surface_layout(&d, &m->s)) die("no such image: format %u, %u x %u x %u, %u mips, %u samples", format, w, h, depth, mips, samples);
    m->format = format, m->htile = with_htile;
}

static void texture_of(Image *m, const uint32_t t[8]) {           // from a T#
    uint32_t code = t[1] >> 20 & 0x1ff, sw = t[3] >> 20 & 31, type = t[3] >> 28, ms = type >= 14;
    memset(m, 0, sizeof *m);
    if (sw != Z_TILED && sw != 27) die("texture tiling %u", sw);
    if (type < 9 || type == 12 || !(t[2] >> 31)) die("not a T#: %08x %08x %08x %08x", t[0], t[1], t[2], t[3]);
    uint8_t f = 1;
    while (f < PDIRECT_FORMAT_COUNT_ && (FORMAT[f].image != code || !(FORMAT[f].flags & (DEPTH | STENCIL)) != (sw != Z_TILED) || (FORMAT[f].border != (t[3] >> 25 & 7)))) f++;
    if (f == PDIRECT_FORMAT_COUNT_) die("texture format 0x%x with tiling %u", code, sw);
    uint32_t w = (t[1] >> 30 | (t[2] & 0xfff) << 2) + 1, h = (t[2] >> 14 & 0x3fff) + 1, mips = ms ? 1 : (t[5] >> 4 & 15) + 1;
    image_of(m, f, type == 10 ? PDIRECT_3D : PDIRECT_2D, w, h, (t[4] & 0x1fff) + 1, mips, ms ? 1u << (t[3] >> 16 & 15) : 1, 0);
    m->gpu = (uint64_t)(t[0] & ~255u) << 8 | (uint64_t)(t[1] & 255) << 40, m->turn = (t[0] & 255) << 8, m->mip = ms ? 0 : t[3] >> 12 & 15, m->layer = type == 10 ? 0 : t[4] >> 16 & 0x1fff;
    if (t[6] >> 21 & 1) {                                            // compressed: only a tile's "cleared" matters here
        uint64_t meta = (uint64_t)(t[6] >> 24) << 8 | (uint64_t)t[7] << 16;
        PdirectSurfaceDesc d = m->s.desc;
        d.htile = 1, d.format = PDIRECT_FORMAT_D32_FLOAT;
        PdirectSurface z;
        if (!pdirect_surface_layout(&d, &z)) die("HTILE of a texture");
        m->htile = 1, m->s.htile_offset = meta - m->gpu, m->s.htile_slice_bytes = z.htile_slice_bytes;
        m->plane = 0;
    }
}
static void load(const Image *m, uint32_t x, uint32_t y, uint32_t z, uint32_t mip, uint32_t sample, uint32_t dst_sel, uint32_t out[4]) {
    uint32_t c[4] = {0}, w = m->s.desc.width >> mip, h = m->s.desc.height >> mip, zero_one[2] = {0, texel_is_int(m->format) ? 1 : u32(1)};
    out[0] = out[1] = out[2] = out[3] = 0;                          // outside, the texture unit returns zeros
    if (mip >= m->s.desc.mips || x >= (w ? w : 1) || y >= (h ? h : 1) || sample >= m->s.desc.samples || z >= (m->s.desc.type == PDIRECT_3D && mip ? m->s.desc.depth >> mip ? m->s.desc.depth >> mip : 1 : m->s.desc.depth)) return;
    uint32_t block = FORMAT[m->format].block;
    const uint8_t *raw = texel(m, mip, x >> block, y >> block, z, sample);
    if (!texel_fetch(m->format, raw, (y & 3) * 4 + (x & 3), c)) die("this BC block is not one of the samples: the software GPU cannot decode BC6H and BC7");
    if (m->htile) {
        uint32_t word = *htile(m, mip, x, y, z);
        if (!(word & 15)) c[0] = m->format == PDIRECT_FORMAT_S8_UINT ? 0 : cleared(m, word);
    }
    // Back to the channels as memory has them; those a format lacks repeat the first ones, as on the console.
    uint32_t in[4] = {0}, n = 0;
    for (int k = 0; k < 4; k++) {
        uint32_t from = FORMAT[m->format].swizzle >> (12 - 4 * k) & 15;
        if (from < 4) in[from] = c[k], n = from >= n ? from + 1 : n;
    }
    for (uint32_t k = n; k < 4; k++) in[k] = in[k % n];
    memcpy(c, in, 16);
    for (int k = 0; k < 4; k++) {
        uint32_t sel = dst_sel >> 3 * k & 7;
        out[k] = sel >= 4 ? c[sel - 4] : sel < 2 ? zero_one[sel] : 0;
    }
}

static uint32_t half_rtz(float f) {                 // f32 to f16, round towards zero
    uint32_t u = u32(f), s = u >> 16 & 0x8000, e = u >> 23 & 255, m = u & 0x7fffff;
    if (e == 255) return s | 0x7c00 | (m ? 0x200 : 0);
    int x = (int)e - 112;
    if (x >= 31) return s | 0x7bff;
    if (x <= 0) return x < -10 ? s : s | (m | 0x800000) >> (14 - x);
    return s | (uint32_t)x << 10 | m >> 13;
}
static float half_to_f(uint32_t h) {
    int e = h >> 10 & 31;
    float m = (float)(h & 1023) / 1024, v = e == 31 ? (h & 1023 ? NAN : INFINITY) : e ? ldexpf(1 + m, e - 15) : ldexpf(m, -14);
    return h & 0x8000 ? -v : v;
}

// ---- shader interpreter ----

typedef struct {                                    // where exports go and interpolants come from
    Vertex *vertex;                                 // of lane 0 (vertex stage)
    uint32_t *prim;                                 // of lane 0
    uint32_t alloc, allocs;
    float (*attr)[3];                               // [slot * 4 + channel][P0, P10, P20], per triangle (pixel stage)
    uint32_t (*color)[4];                           // of lane 0: 32-bit floats or integers
    int color_done;
    uint32_t color_format;                          // SPI_SHADER_COL_FORMAT
} Io;

static uint32_t scalar(Wave *w, uint32_t r, uint32_t literal) {
    if (r == 124) return w->m0;
    if (r == 125) return 0;                         // null
    if (r == 126) return (uint32_t)w->exec;
    if (r == 127) return (uint32_t)(w->exec >> 32);
    if (r < 108) return w->s[r];
    if (r >= 128 && r <= 192) return r - 128;
    if (r >= 193 && r <= 208) return 192 - r;       // -1 .. -16
    static const float F[] = {0.5f, -0.5f, 1, -1, 2, -2, 4, -4};
    if (r >= 240 && r <= 247) return u32(F[r - 240]);
    if (r == 255) return literal;
    die("scalar operand %u", r);
}
static uint32_t operand(Wave *w, uint32_t r, uint32_t literal, int lane) { return r >= 256 ? w->v[r - 256][lane] : scalar(w, r, literal); }
static void set_scalar(Wave *w, uint32_t r, uint32_t v) {
    if (r == 124) w->m0 = v;
    else if (r == 126) w->exec = (w->exec & ~0xffffffffull) | v;
    else if (r == 127) w->exec = (w->exec & 0xffffffff) | (uint64_t)v << 32;
    else if (r < 108) w->s[r] = v;
    else die("write to scalar %u", r);
}
#define LANES for (int l = 0; l < 64; l++) if (w->exec >> l & 1)

static void vop(Wave *w, uint32_t op, uint32_t dst, uint32_t a, uint32_t b, uint32_t c, uint32_t lit) {   // VOP2 numbering
    uint64_t sel = scalar(w, c, 0) | (uint64_t)scalar(w, c + 1, 0) << 32;
    LANES {
        uint32_t x = operand(w, a, lit, l), y = operand(w, b, lit, l), *d = &w->v[dst][l];
        switch (op) {
        case 0x01: *d = sel >> l & 1 ? y : x; break;
        case 0x03: *d = u32(f32(x) + f32(y)); break;
        case 0x04: *d = u32(f32(x) - f32(y)); break;
        case 0x08: *d = u32(f32(x) * f32(y)); break;
        case 0x10: *d = u32(fmaxf(f32(x), f32(y))); break;
        case 0x25: *d = x + y; break;
        case 0x2b: *d = u32(fmaf(f32(x), f32(y), f32(*d))); break;
        case 0x2f: *d = half_rtz(f32(x)) | half_rtz(f32(y)) << 16; break;
        default: die("VOP2 opcode 0x%x", op);
        }
    }
}

static void run(Wave *w, uint64_t code, Io *io) {
    for (uint32_t steps = 0;; steps++) {
        if (steps > 10000) die("the shader does not end");
        const uint32_t *p = mem(code, 8), i = p[0], q = p[1];
        uint32_t len = 1;
        if (i >> 23 == 0x17f) {                                                      // SOPP
            uint32_t op = i >> 16 & 0x7f;
            int jump = 0;
            switch (op) {
            case 0x01: return;                                                       // s_endpgm
            case 0x05: jump = w->scc; break;                                         // s_cbranch_scc1
            case 0x08: jump = !w->exec; break;                                       // s_cbranch_execz
            case 0x0a: case 0x0c: break;                                             // s_barrier, s_waitcnt
            case 0x10:                                                               // s_sendmsg
                if ((i & 0xffff) != 9) die("message %u", i & 0xffff);
                io->alloc = w->m0, io->allocs++;
                break;
            default: die("SOPP opcode 0x%x", op);
            }
            if (jump) code += (uint64_t)(int64_t)(int16_t)i * 4;
        } else if (i >> 23 == 0x17d) {                                               // SOP1
            uint32_t op = i >> 8 & 255, d = i >> 16 & 127, r = i & 255;
            len += r == 255;
            if (op == 0x03) set_scalar(w, d, scalar(w, r, q));                       // s_mov_b32
            else if (op == 0x04 || op == 0x0a) {                                     // s_mov_b64, s_wqm_b64: quads are not modelled
                uint32_t lo = scalar(w, r, q), hi = scalar(w, r + 1, q);
                set_scalar(w, d, lo), set_scalar(w, d + 1, hi);
            } else die("SOP1 opcode 0x%x", op);
        } else if (i >> 30 == 2) {                                                   // SOP2
            uint32_t op = i >> 23 & 127, d = i >> 16 & 127, ra = i & 255, rb = i >> 8 & 255;
            len += ra == 255 || rb == 255;
            uint32_t a = scalar(w, ra, q), b = scalar(w, rb, q), r = 0;
            switch (op) {
            case 0x00: r = a + b, w->scc = r < a; break;                             // s_add_u32
            case 0x0e: r = a & b, w->scc = r != 0; break;
            case 0x0f: {                                                             // s_and_b64
                const uint32_t hi = scalar(w, ra + 1, q) & scalar(w, rb + 1, q);
                r = a & b, w->scc = (r | hi) != 0;
                set_scalar(w, d, r), r = hi, d++;
                break;
            }
            case 0x10: r = a | b, w->scc = r != 0; break;
            case 0x1e: r = a << (b & 31), w->scc = r != 0; break;
            case 0x27: {
                uint32_t at = b & 31, n = b >> 16 & 127;
                r = n >= 32 ? a >> at : a >> at & ((1u << n) - 1);
                w->scc = r != 0;
                break;
            }
            case 0x29: {                                                             // s_bfe_u64
                uint64_t v = ra == 193 ? ~0ull : (die("s_bfe_u64 of %u", ra), 0ull);
                uint32_t at = b & 63, n = b >> 16 & 127;
                v = n >= 64 ? v >> at : v >> at & ((1ull << n) - 1);
                w->scc = v != 0;
                set_scalar(w, d, (uint32_t)v), r = (uint32_t)(v >> 32), d++;
                break;
            }
            case 0x32: r = (a & 0xffff) | b << 16; break;
            default: die("SOP2 opcode 0x%x", op);
            }
            set_scalar(w, d, r);
        } else if (i >> 26 == 0x3d) {                                                // SMEM
            len = 2;
            uint32_t op = i >> 18 & 255, base = (i & 63) << 1, d = i >> 6 & 127;
            if (op > 4 || q >> 25 != 125) die("SMEM opcode 0x%x", op);
            uint64_t at = (w->s[base] | (uint64_t)w->s[base + 1] << 32) + (uint64_t)((int64_t)(int32_t)(q << 11) >> 11);
            const uint32_t *src = mem(at & ~3ull, 4u << op);
            for (uint32_t k = 0; k < 1u << op; k++) set_scalar(w, d + k, src[k]);
        } else if (i >> 25 == 0x3f) {                                                // VOP1
            uint32_t op = i >> 9 & 255;
            len += (i & 511) == 255;
            if (op != 1 && op != 7) die("VOP1 opcode 0x%x", op);
            LANES {
                uint32_t v = operand(w, i & 511, q, l);
                w->v[i >> 17 & 255][l] = op == 1 ? v : f32(v) >= 0 ? (uint32_t)f32(v) : 0;   // v_mov_b32, v_cvt_u32_f32
            }
        } else if (i >> 25 == 0x3e) {                                                // VOPC
            const uint32_t op = i >> 17 & 255;
            if (op != 0xc2 && op != 0xc4) die("VOPC opcode 0x%x", op);               // v_cmp_eq_u32, v_cmp_gt_u32
            len += (i & 511) == 255;
            uint64_t r = 0;
            LANES {
                const uint32_t a = operand(w, i & 511, q, l), b = w->v[i >> 9 & 255][l];
                r |= (uint64_t)(op == 0xc2 ? a == b : a > b) << l;
            }
            w->s[106] = (uint32_t)r, w->s[107] = (uint32_t)(r >> 32);
        } else if (!(i >> 31)) {                                                     // VOP2
            len += (i & 511) == 255;
            vop(w, i >> 25 & 63, i >> 17 & 255, i & 511, 256 + (i >> 9 & 255), 106, q);
        } else if (i >> 26 == 0x35) {                                                // VOP3
            len = 2;
            uint32_t op = i >> 16 & 1023;
            if (i & 0xff00 || q >> 27) die("VOP3 modifiers");
            if (op == 0xc4 || op == 0x169) {                                         // v_cmp_gt_u32, v_mul_lo_u32
                uint64_t r = 0;
                if ((q & 511) == 255 || (q >> 9 & 511) == 255) die("VOP3 literal");
                LANES {
                    const uint32_t a = operand(w, q & 511, 0, l), b = operand(w, q >> 9 & 511, 0, l);
                    if (op == 0xc4) r |= (uint64_t)(a > b) << l;
                    else w->v[i & 255][l] = a * b;
                }
                if (op == 0xc4) set_scalar(w, i & 127, (uint32_t)r), set_scalar(w, (i & 127) + 1, (uint32_t)(r >> 32));
                code += 8;
                continue;
            }
            if (op < 0x100 || op >= 0x140) die("VOP3 opcode 0x%x", op);
            int lit = (q & 511) == 255 || (q >> 9 & 511) == 255;
            len += (uint32_t)lit;
            vop(w, op - 0x100, i & 255, q & 511, q >> 9 & 511, q >> 18 & 511, lit ? *(const uint32_t *)mem(code + 8, 4) : 0);
        } else if (i >> 26 == 0x32) {                                                // VINTRP
            uint32_t op = i >> 16 & 3;
            if (!io->attr || op > 1) die("VINTRP opcode %u", op);
            const float *a = io->attr[(i >> 10 & 63) * 4 + (i >> 8 & 3)];
            LANES {
                float x = f32(w->v[i & 255][l]);
                uint32_t *d = &w->v[i >> 18 & 255][l];
                *d = u32(op ? f32(*d) + x * a[2] : a[0] + x * a[1]);
            }
        } else if (i >> 26 == 0x38) {                                                // MUBUF
            len = 2;
            uint32_t op = i >> 18 & 127, srsrc = (q >> 16 & 31) << 2, data = q >> 8 & 255;
            const int typed = op == 3 || op == 7;                                    // buffer_load_format_xyzw and _store_
            if ((op != 0x0f && !typed) || !(i >> 13 & 1) || i >> 12 & 1 || q >> 24 != 128) die("MUBUF opcode 0x%x or its addressing", op);
            const uint32_t *d = &w->s[srsrc];
            uint64_t base = d[0] | (uint64_t)(d[1] & 0xffff) << 32;
            uint32_t stride = d[1] >> 16 & 0x3fff;
            if ((d[3] >> 30) != 0 || !stride) die("not a V#: %08x %08x %08x %08x", d[0], d[1], d[2], d[3]);
            if (typed) {
                uint8_t f = 1;
                while (f < PDIRECT_FORMAT_COUNT_ && FORMAT[f].image != (d[3] >> 12 & 0x7f)) f++;
                if (f == PDIRECT_FORMAT_COUNT_ || FORMAT[f].bytes != stride || !texel_is_int(f)) die("V# format 0x%x with a stride of %u", d[3] >> 12 & 0x7f, stride);
                LANES {
                    const uint32_t index = w->v[q & 255][l];
                    if (index >= d[2]) die("texel %u of a buffer of %u", index, d[2]);
                    uint8_t *at = mem(base + (uint64_t)index * stride, stride);
                    uint32_t c[4] = {0};
                    if (op == 7) for (uint32_t k = 0; k < 4; k++) c[k] = w->v[data + k][l];
                    if (op == 7) memcpy(at, c, stride);
                    else for (uint32_t k = (memcpy(c, at, stride), 0); k < 4; k++) w->v[data + k][l] = c[k];
                }
                code += 8;
                continue;
            }
            LANES {
                uint32_t index = w->v[q & 255][l];
                if (index >= d[2]) die("vertex %u of a buffer of %u", index, d[2]);
                if ((base + (uint64_t)index * stride) & 3) die("vertex %u is not at a multiple of 4: the PS5 reads another place", index);
                const uint32_t *src = mem(base + (uint64_t)index * stride + (i & 0xfff), 12);
                for (int k = 0; k < 3; k++) w->v[data + (uint32_t)k][l] = src[k];
            }
        } else if (i >> 26 == 0x3c) {                                                // MIMG
            len = 2;
            uint32_t op = (i >> 18 & 127) | (i & 1) << 7, dim = i >> 3 & 7, at = q & 255, data = q >> 8 & 255, *t = &w->s[(q >> 16 & 31) << 2];
            int sample = op == 0x20 || op == 0x27, ms = dim == 7;                    // image_sample, image_sample_lz
            if ((i >> 8 & 15) != 15 || i >> 15 & 7 || i >> 1 & 3 || q >> 30) die("MIMG modifiers");
            const int raw = (op == 0 && !ms) || op == 8;                             // image_load, image_store of mip 0 of the view
            if (!sample && !(op == 1 && (dim == 5 || dim == 2)) && !(op == 0 && ms) && !(raw && (dim == 5 || dim == 2))) die("MIMG opcode 0x%x of dimension %u", op, dim);
            static const uint8_t TYPE[] = {8, 9, 10, 11, 12, 13, 14, 15};
            if (sample ? dim != 1 : !(i >> 12 & 1)) die("MIMG addressing");
            if (t[3] >> 28 != TYPE[dim]) die("the shader reads dimension %u, the T# is of type %u", dim, t[3] >> 28);
            Image m;
            texture_of(&m, t);
            LANES {
                uint32_t c[4], out[4], mip = m.mip;
                for (uint32_t k = 0; k < 4; k++) c[k] = w->v[at + k][l];
                if (raw) {
                    uint32_t mw, mh;
                    const uint32_t bytes = FORMAT[m.format].bytes;
                    pdirect_mip_size(&m.s, 0, mip, &mw, &mh);
                    uint32_t own = 0;                                                // the format's channels in order, 0 or 1 where it has none
                    for (uint32_t k = 0; k < 4; k++) own |= (uint32_t)(uint8_t[]){4, 5, 6, 7, 0, 1}[FORMAT[m.format].swizzle >> (12 - 4 * k) & 15] << 3 * k;
                    if (!texel_is_int(m.format) || FORMAT[m.format].block || (t[3] & 0xfff) != own) die("not a raw view");
                    if (c[0] >= mw || c[1] >= mh || c[2] + m.layer >= m.s.desc.depth) die("texel %u, %u, %u of %u x %u x %u", c[0], c[1], c[2] + m.layer, mw, mh, m.s.desc.depth);
                    uint8_t *to = texel(&m, mip, c[0], c[1], c[2] + m.layer, 0);
                    uint32_t v[4] = {0};
                    if (op == 8) for (uint32_t k = 0; k < 4; k++) v[k] = w->v[data + k][l];
                    if (op == 8) memcpy(to, v, bytes);
                    else for (uint32_t k = (memcpy(v, to, bytes), 0); k < 4; k++) w->v[data + k][l] = own >> 3 * k & 4 ? v[k] : own >> 3 * k & 7;
                    continue;
                }
                if (sample) {                                                        // coordinates do not change over a triangle here: no derivatives
                    const uint32_t *smp = &w->s[(q >> 21 & 31) << 2];
                    const int linear = smp[2] >> 20 & 1, lod = op == 0x27 ? 0 : (int)((smp[1] & 0xfff) + 128) >> 8;
                    mip += (uint32_t)lod < m.s.desc.mips - mip ? (uint32_t)lod : m.s.desc.mips - mip - 1;
                    int px[2], py[2];
                    float wx, wy, sum[4] = {0};
                    const uint32_t mw = m.s.desc.width >> mip, mh = m.s.desc.height >> mip;
                    texel_coord(smp[0] & 7, linear, f32(c[0]), mw ? (int)mw : 1, px, &wx), texel_coord(smp[0] >> 3 & 7, linear, f32(c[1]), mh ? (int)mh : 1, py, &wy);
                    for (int n = 0; n < 4; n++) {
                        const float part = (n & 1 ? wx : 1 - wx) * (n & 2 ? wy : 1 - wy);
                        const uint32_t border = smp[3] >> 30;
                        for (int k = 0; k < 4; k++) {                          // the T#'s choice of channels holds for the border too
                            const uint32_t sel = t[3] >> 3 * k & 7;
                            out[k] = u32(sel == 1 || (sel >= 4 && (border == 2 || (border == 1 && sel == 7))) ? 1 : 0);
                        }
                        if (px[n & 1] >= 0 && py[n >> 1] >= 0) load(&m, (uint32_t)px[n & 1], (uint32_t)py[n >> 1], m.layer, mip, 0, t[3] & 0xfff, out);
                        for (int k = 0; part > 0 && k < 4; k++) sum[k] += part * f32(out[k]);
                    }
                    for (uint32_t k = 0; k < 4; k++) w->v[data + k][l] = u32(sum[k]);
                    continue;
                }
                load(&m, c[0], c[1], c[2] + m.layer, ms ? 0 : c[3] + mip, ms ? c[3] : 0, t[3] & 0xfff, out);
                for (uint32_t k = 0; k < 4; k++) w->v[data + k][l] = out[k];
            }
        } else if (i >> 26 == 0x3e) {                                                // EXP
            len = 2;
            uint32_t target = i >> 4 & 63, en = i & 15;
            LANES {
                uint32_t e[4];
                for (int k = 0; k < 4; k++) e[k] = w->v[q >> 8 * k & 255][l];
                if (target == 20 && io->prim) io->prim[l] = e[0];
                else if (target == 12 && io->vertex) {
                    if (!(i >> 12 & 1) || !(i >> 11 & 1) || en != 15) die("pos0 needs done, vm and all components");
                    for (int k = 0; k < 4; k++) io->vertex[l].pos[k] = f32(e[k]);
                    io->vertex[l].pos_done++;
                } else if (target >= 32 && target < 36 && io->vertex) {
                    for (int k = 0; k < 4; k++) if (en >> k & 1) io->vertex[l].param[target - 32][k] = f32(e[k]);
                } else if (!target && io->color) {
                    if ((i >> 10 & 1) != (io->color_format == 4) || (io->color_format != 4 && io->color_format != 9)) die("mrt0 is not of the format the registers say");
                    for (int k = 0; k < 4; k++) io->color[l][k] = io->color_format == 9 ? e[k] : u32(half_to_f(w->v[q >> (k & 2 ? 8 : 0) & 255][l] >> (k & 1 ? 16 : 0) & 0xffff));
                    if (!(i >> 11 & 1) || !(i >> 12 & 1)) die("the last export needs done and vm");
                    io->color_done = 1;
                } else die("export to %u", target);
            }
            if (!target && !w->exec) io->color_done = 1;
        } else die("instruction %08x at 0x%llx", i, (unsigned long long)code);
        code += len * 4;
    }
}

// ---- draw ----

static uint32_t cx(const Pm4State *s, uint32_t r) {
    if (!s->cx_set[r]) die("the draw depends on %s, which nothing set", pm4_reg_name(SPACE_CX, r));
    return s->cx[r];
}
static uint32_t sh(const Pm4State *s, uint32_t r) {
    if (!s->sh_set[r]) die("the draw depends on %s, which nothing set", pm4_reg_name(SPACE_SH, r));
    return s->sh[r];
}

typedef struct {                                    // where a draw's pixels go
    Image color, depth, stencil;
    int has_color, has_depth, has_stencil, is_int, clamps;
    uint32_t mask, blend, sx, samples, control;
    float constant[4];
} Targets;

// Two quads at once (RB+): the export unit must pack each target's colours the way the target holds them, or the pixels are wrong.
// Returns whether the draw goes that way.
static int exports(const Pm4State *s) {
    static const uint8_t PACK[32] = {[1] = 5, 9, 5, 1, 9, 3, 3, 4, 4, 5, [16] = 6, 7, 7, 8, [24] = 11};
    const uint32_t down = s->cx[CX_SX_PS_DOWNCONVERT];
    if (cx(s, CX_DB_SHADER_CONTROL) >> 15 & 1) {
        if (down | s->cx[CX_SX_BLEND_OPT_EPSILON] | s->cx[CX_SX_BLEND_OPT_CONTROL]) die("SX_PS_DOWNCONVERT %x left over from RB+", down);
        return 0;
    }
    const uint32_t shader = cx(s, CX_CB_SHADER_MASK), mask = cx(s, CX_CB_TARGET_MASK) & shader, info0 = cx(s, CX_CB_COLOR0_INFO);
    uint32_t out = cx(s, CX_SPI_SHADER_COL_FORMAT);
    if (!s->cx_set[CX_SX_PS_DOWNCONVERT] || s->cx[CX_SX_PS_DOWNCONVERT_CONTROL] != 0xff || !down) die("RB+ without SX_PS_DOWNCONVERT");
    if (!out) die("RB+ without an export format");
    if (!shader && !(info0 >> 2 & 31)) die("depth alone with RB+ needs a colour format");
    for (uint32_t i = 0; i < 8; i++) {
        if (!(shader >> 4 * i & 15)) continue;
        const uint32_t info = s->cx_set[CX_CB_COLOR0_INFO + 15 * i] ? s->cx[CX_CB_COLOR0_INFO + 15 * i] : 0, format = info >> 2 & 31, to = down >> 4 * i & 15, from = out & 15;
        out >>= 4;
        if (!(mask >> 4 * i & 15) || !format) continue;
        const uint32_t want = PACK[format] == 9 && info >> 11 & 1 ? 10 : PACK[format];
        if (want ? to != want : to > (i ? 0u : 1u)) die("SX_PS_DOWNCONVERT %x for target %u of colour format %u, export format %u", down, i, format, from);
    }
    return 1;
}
int host_exports(const Pm4State *s, char *err, size_t errn) {              // -1: err says what is wrong
    err_text = err, err_size = errn;
    if (setjmp(stop)) return -1;
    return exports(s);
}

static void targets(const Pm4State *s, Targets *t) {
    memset(t, 0, sizeof *t);
    uint32_t info = cx(s, CX_CB_COLOR0_INFO), format = info >> 2 & 31, zi = cx(s, CX_DB_Z_INFO), si = cx(s, CX_DB_STENCIL_INFO);
    t->samples = 1u << (cx(s, CX_PA_SC_AA_CONFIG) & 7);
    t->mask = cx(s, CX_CB_TARGET_MASK) & cx(s, CX_CB_SHADER_MASK) & 15, t->control = cx(s, CX_CB_COLOR_CONTROL), t->blend = t->mask ? cx(s, CX_CB_BLEND0_CONTROL) : 0, t->sx = cx(s, CX_SX_MRT0_BLEND_OPT);
    if (t->mask && !(t->blend >> 30 & 1) && t->sx != 0x06000600) die("SX_MRT0_BLEND_OPT without blending");
    if (cx(s, CX_CB_TARGET_MASK) >> 4) die("one colour target only");
    if (t->control != (t->mask || cx(s, CX_CB_TARGET_MASK) ? 0xcc0010u : 0xcc0000u)) die("CB_COLOR_CONTROL");
    if ((t->samples > 1) != (cx(s, CX_PA_SC_MODE_CNTL_0) & 1)) die("MSAA_ENABLE");
    if (format && t->mask) {
        uint32_t swap = info >> 11 & 3, number = info >> 8 & 7, a2 = cx(s, CX_CB_COLOR0_ATTRIB2), a3 = cx(s, CX_CB_COLOR0_ATTRIB3), view = cx(s, CX_CB_COLOR0_VIEW);
        uint8_t f = 1;
        while (f < PDIRECT_FORMAT_COUNT_ && (FORMAT[f].cb != format || FORMAT[f].number != number || FORMAT[f].swap != swap || !(FORMAT[f].flags & TARGET))) f++;
        if (f == PDIRECT_FORMAT_COUNT_) die("colour format %u, number type %u, swap %u", format, number, swap);
        if ((a3 >> 14 & 31) != 27) die("colour tiling %u", a3 >> 14 & 31);
        image_of(&t->color, f, (a3 >> 24 & 3) == 2 ? PDIRECT_3D : PDIRECT_2D, (a2 >> 14 & 0x3fff) + 1, (a2 & 0x3fff) + 1, (a3 & 0x1fff) + 1, (a2 >> 28) + 1,
                 1u << (cx(s, CX_CB_COLOR0_ATTRIB) >> 12 & 7), 0);
        t->color.gpu = (uint64_t)cx(s, CX_CB_COLOR0_BASE) << 8 | (uint64_t)cx(s, CX_CB_COLOR0_BASE_EXT) << 40;
        t->color.mip = view >> 26 & 15, t->color.layer = view & 0x1fff;
        t->has_color = 1, t->is_int = texel_is_int(f), t->clamps = !!(info >> 15 & 1);
        if (t->color.s.desc.samples != t->samples) die("%u samples into a colour target of %u", t->samples, t->color.s.desc.samples);
    }
    for (int i = 0; i < 4; i++) t->constant[i] = t->blend >> 30 & 1 && s->cx_set[CX_CB_BLEND_RED + i] ? f32(s->cx[CX_CB_BLEND_RED + i]) : 0;
    if (zi & 3 || si & 1) {
        uint32_t xy = cx(s, CX_DB_DEPTH_SIZE_XY), view = cx(s, CX_DB_DEPTH_VIEW), first = (view & 0x7ff) | (view >> 11 & 3) << 11, last = view >> 13 & 0x7ff;
        uint8_t f = !(zi & 3) ? PDIRECT_FORMAT_S8_UINT : (zi & 3) == 1 ? PDIRECT_FORMAT_D16_UNORM : si & 1 ? PDIRECT_FORMAT_D32_FLOAT_S8_UINT : PDIRECT_FORMAT_D32_FLOAT;
        int h = !!(zi >> 29 & 1);
        Image *m = &t->depth;
        if ((zi >> 4 & 31) != Z_TILED && zi & 3) die("depth tiling %u", zi >> 4 & 31);
        image_of(m, f == PDIRECT_FORMAT_D32_FLOAT_S8_UINT ? PDIRECT_FORMAT_D32_FLOAT : f, PDIRECT_2D, (xy & 0x3fff) + 1, (xy >> 16 & 0x3fff) + 1, last + 1, (zi >> 16 & 15) + 1,
                 1u << (zi >> 2 & 3), f != PDIRECT_FORMAT_S8_UINT);
        if (m->s.desc.samples != t->samples && zi & 3) die("%u samples into a depth target of %u", t->samples, m->s.desc.samples);
        m->gpu = (uint64_t)cx(s, CX_DB_Z_WRITE_BASE) << 8 | (uint64_t)cx(s, CX_DB_Z_WRITE_BASE_HI) << 40;
        m->mip = view >> 26 & 15, m->layer = first, m->htile = h;
        m->s.htile_offset = h ? ((uint64_t)cx(s, CX_DB_HTILE_DATA_BASE) << 8 | (uint64_t)cx(s, CX_DB_HTILE_DATA_BASE_HI) << 40) - m->gpu : 0;
        t->has_depth = zi & 3 ? 1 : 0;
        if (si & 1) {
            t->stencil = *m, t->has_stencil = 1;
            image_of(&t->stencil, PDIRECT_FORMAT_S8_UINT, PDIRECT_2D, m->s.desc.width, m->s.desc.height, m->s.desc.depth, m->s.desc.mips, t->samples, 0);
            t->stencil.gpu = (uint64_t)cx(s, CX_DB_STENCIL_WRITE_BASE) << 8 | (uint64_t)cx(s, CX_DB_STENCIL_WRITE_BASE_HI) << 40;
        }
    }
}

// A cleared tile gets its pixels when the depth unit first touches it
static void unclear(const Targets *t, uint32_t x, uint32_t y) {
    const Image *m = &t->depth;
    if (!m->htile) return;
    uint32_t *word = htile(m, m->mip, x, y, m->layer), w = m->s.desc.width >> m->mip, h = m->s.desc.height >> m->mip, none = 0;
    if (*word & 15) return;
    uint32_t z = cleared(m, *word);
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t px = (x & ~7u) + (i & 7), py = (y & ~7u) + i / 8;
        if (px >= (w ? w : 1) || py >= (h ? h : 1)) continue;
        for (uint32_t k = 0; k < t->samples; k++) {
            uint32_t v[4] = {z};
            texel_encode(m->format, v, texel(m, m->mip, px, py, m->layer, k));
            if (t->has_stencil) memcpy(texel(&t->stencil, m->mip, px, py, m->layer, k), &none, 1);
        }
    }
    *word = t->has_stencil ? 0xfffff3ff : 0xfffc000f;
}

static int compares(uint32_t f, float a, float b) { return (f & 1 && a < b) || (f & 2 && a == b) || (f & 4 && a > b); }
static uint32_t stencil_op(uint32_t op, uint32_t old, uint32_t ref) {
    switch (op) {
    case 0: return old;
    case 1: return 0;
    case 3: return ref;
    case 5: return old < 255 ? old + 1 : 255;
    case 6: return old ? old - 1 : 0;
    case 7: return ~old & 255;
    case 8: return (old + 1) & 255;
    case 9: return (old - 1) & 255;
    }
    die("stencil operation %u", op);
}
// Tests one sample and updates depth and stencil. 1 if its colour is written.
static int test_sample(const Pm4State *s, const Targets *t, int front, uint32_t x, uint32_t y, uint32_t k, float z) {
    uint32_t zc = cx(s, CX_DB_DEPTH_CONTROL);
    int stencil_ok = 1, depth_ok = 1;
    uint8_t *zp = NULL, *sp = NULL;
    if ((zc & 2 && !t->has_depth) || (zc & 1 && !t->has_stencil)) die("depth or stencil test without its target");
    if (zc & 2) {
        uint32_t old[4], now[4] = {u32(z)};
        zp = texel(&t->depth, t->depth.mip, x, y, t->depth.layer, k);
        texel_decode(t->depth.format, zp, old);
        uint8_t raw[4];
        texel_encode(t->depth.format, now, raw), texel_decode(t->depth.format, raw, now);   // compared as it would be stored
        z = f32(now[0]), depth_ok = compares(zc >> 4 & 7, z, f32(old[0]));
    }
    if (zc & 1) {
        uint32_t v = cx(s, front ? CX_DB_STENCILREFMASK : CX_DB_STENCILREFMASK_BF), ref = v & 255, cmask = v >> 8 & 255, wmask = v >> 16 & 255;
        uint32_t ops = cx(s, CX_DB_STENCIL_CONTROL) >> (front ? 0 : 12);
        sp = texel(&t->stencil, t->stencil.mip, x, y, t->stencil.layer, k);
        stencil_ok = compares(zc >> (front ? 8 : 20) & 7, (float)(ref & cmask), (float)(*sp & cmask));
        uint32_t next = stencil_op(!stencil_ok ? ops & 15 : depth_ok ? ops >> 4 & 15 : ops >> 8 & 15, *sp, ref);
        *sp = (uint8_t)((next & wmask) | (*sp & ~wmask));
    }
    if (stencil_ok && depth_ok && zc & 2 && zc & 4) {
        uint32_t v[4] = {u32(z)};
        texel_encode(t->depth.format, v, zp);
    }
    return stencil_ok && depth_ok;
}

static void write_color(const Targets *t, uint32_t x, uint32_t y, uint32_t k, const uint32_t in[4]) {
    uint8_t *p = texel(&t->color, t->color.mip, x, y, t->color.layer, k);
    uint32_t out[4], old[4];
    memcpy(out, in, 16);
    if (t->mask != 15 || t->blend >> 30 & 1) texel_decode(t->color.format, p, old);
    if (t->blend >> 30 & 1) {
        float src[4], dst[4], to[4];
        const uint32_t v = t->blend, av = v >> 29 & 1 ? v >> 16 : v;
        const PdirectBlend b = {1, v & 31, v >> 8 & 31, v >> 5 & 7, av & 31, av >> 8 & 31, av >> 5 & 7, 0};
        if (t->is_int) die("blending integers");
        if ((t->sx >> 8 & 7) != b.op + 1u || (t->sx >> 24 & 7) != b.op_alpha + 1u) die("SX_MRT0_BLEND_OPT says %08x for blend equation %08x", t->sx, v);
        for (int n = 0; n < 4; n++) {
            const uint8_t f = (const uint8_t[]){b.src, b.dst, b.src_alpha, b.dst_alpha}[n];
            if (f > 20 || f == 11 || f == 12 || (f >= 15 && f <= 18)) die("blend factor %u", f);
        }
        memcpy(src, in, 16), memcpy(dst, old, 16);
        texel_blend(&b, t->clamps, src, dst, t->constant, to);
        memcpy(out, to, 16);
    }
    for (int c = 0; c < 4; c++) if (!(t->mask >> c & 1)) out[c] = old[c];
    texel_encode(t->color.format, out, p);
}

static void triangle(const Pm4State *s, const Targets *to, const Vertex *t[3], HostDraw *out) {
    uint32_t tl = cx(s, CX_PA_SC_VPORT_SCISSOR_0_TL), br = cx(s, CX_PA_SC_VPORT_SCISSOR_0_BR), all = cx(s, CX_PA_SC_SCREEN_SCISSOR_BR);
    int left = tl & 0x7fff, top = tl >> 16 & 0x7fff, right = (int)fminf((float)(br & 0x7fff), (float)(all & 0xffff)), bottom = (int)fminf((float)(br >> 16 & 0x7fff), (float)(all >> 16));
    float sx = f32(cx(s, CX_PA_CL_VPORT_XSCALE)), ox = f32(cx(s, CX_PA_CL_VPORT_XOFFSET)), sy = f32(cx(s, CX_PA_CL_VPORT_YSCALE)),
          oy = f32(cx(s, CX_PA_CL_VPORT_YOFFSET)), sz = f32(cx(s, CX_PA_CL_VPORT_ZSCALE)), oz = f32(cx(s, CX_PA_CL_VPORT_ZOFFSET));
    float x[3], y[3], z[3], iw[3];
    if (cx(s, CX_PA_CL_VTE_CNTL) != 0x43f) die("viewport transform is off");
    for (int k = 0; k < 3; k++) {
        if (t[k]->pos[3] <= 0) die("a vertex behind the eye: this rasterizer does not clip");
        iw[k] = 1 / t[k]->pos[3];
        x[k] = t[k]->pos[0] * iw[k] * sx + ox, y[k] = t[k]->pos[1] * iw[k] * sy + oy, z[k] = t[k]->pos[2] * iw[k] * sz + oz;
    }
    float area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
    uint32_t mode = cx(s, CX_PA_SU_SC_MODE_CNTL);
    if (area == 0) return;
    // y points down on screen, so a positive area is clockwise there; FACE = 0 makes counter-clockwise the front
    int front = (area < 0) != (mode >> 2 & 1);
    if (mode & (front ? 1 : 2)) { out->culled++; return; }
    // depth bias: units of the smallest step, and the steepest slope
    float bias = 0, dzdx = ((z[1] - z[0]) * (y[2] - y[0]) - (z[2] - z[0]) * (y[1] - y[0])) / area, dzdy = ((z[2] - z[0]) * (x[1] - x[0]) - (z[1] - z[0]) * (x[2] - x[0])) / area;
    if (mode >> (front ? 11 : 12) & 1) {
        uint32_t r = front ? CX_PA_SU_POLY_OFFSET_FRONT_SCALE : CX_PA_SU_POLY_OFFSET_BACK_SCALE, fmt = cx(s, CX_PA_SU_POLY_OFFSET_DB_FMT_CNTL);
        float most = fmaxf(fabsf(z[0]), fmaxf(fabsf(z[1]), fabsf(z[2]))), step = ldexpf(1, (int8_t)(fmt & 255) + (fmt >> 8 & 1 ? ilogbf(most > 0 ? most : 1) : 0));
        bias = f32(cx(s, r)) / 16 * fmaxf(fabsf(dzdx), fabsf(dzdy)) + f32(cx(s, r + 1)) * step;
        float limit = f32(cx(s, CX_PA_SU_POLY_OFFSET_CLAMP));
        if (limit > 0) bias = fminf(bias, limit);
        if (limit < 0) bias = fmaxf(bias, limit);
    }
    uint32_t clip = cx(s, CX_PA_CL_CLIP_CNTL);
    float zmin = f32(cx(s, CX_PA_SC_VPORT_ZMIN_0)), zmax = f32(cx(s, CX_PA_SC_VPORT_ZMAX_0));
    // interpolants, linked the way SPI_PS_INPUT_CNTL says
    float attr[32 * 4][3];
    uint32_t inputs = cx(s, CX_SPI_PS_IN_CONTROL) & 63;
    for (uint32_t i = 0; i < inputs; i++) {
        uint32_t link = cx(s, CX_SPI_PS_INPUT_CNTL_0 + i), from = link & 31;
        if (link & 0x20 || from > 3) die("pixel input %u reads parameter %u", i, link & 63);
        for (int c = 0; c < 4; c++) {
            float a = t[0]->param[from][c];
            attr[i * 4 + (uint32_t)c][0] = a, attr[i * 4 + (uint32_t)c][1] = t[1]->param[from][c] - a, attr[i * 4 + (uint32_t)c][2] = t[2]->param[from][c] - a;
        }
    }
    uint32_t ena = cx(s, CX_SPI_PS_INPUT_ENA), users = sh(s, SH_SPI_SHADER_PGM_RSRC2_PS) >> 1 & 31;
    if (ena != 2 && ena != 0x302) die("SPI_PS_INPUT_ENA");
    uint64_t code = (uint64_t)sh(s, SH_SPI_SHADER_PGM_LO_PS) << 8 | (uint64_t)(sh(s, SH_SPI_SHADER_PGM_HI_PS) & 255) << 40;
    int x0 = (int)fmaxf((float)left, floorf(fminf(x[0], fminf(x[1], x[2])))), x1 = (int)fminf((float)right - 1, ceilf(fmaxf(x[0], fmaxf(x[1], x[2]))));
    int y0 = (int)fmaxf((float)top, floorf(fminf(y[0], fminf(y[1], y[2])))), y1 = (int)fminf((float)bottom - 1, ceilf(fmaxf(y[0], fmaxf(y[1], y[2]))));
    const uint32_t samples = to->samples, loc[2] = {cx(s, CX_PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0), samples > 4 ? cx(s, CX_PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_1) : 0};
    const uint32_t keep = cx(s, CX_PA_SC_AA_MASK_X0Y0_X1Y0) & 0xffff;
    const int expand = to->depth.htile && cx(s, CX_DB_RENDER_CONTROL) >> 6 & 1;
    if (!keep) return;
    const int by_alpha = cx(s, CX_DB_ALPHA_TO_MASK) & 1;
    float alpha = 1;                                  // known before shading only if constant over the triangle
    if (by_alpha) alpha = attr[3][0];
    if (by_alpha && (inputs != 1 || attr[3][1] != 0 || attr[3][2] != 0 || (alpha != 0 && alpha != 1))) die("alpha to coverage of anything but 0 or 1");
    static Wave w;
    uint32_t at[64][3], n = 0, rgba[64][4];
#define FLUSH() do { \
        if (n) { \
            Io io = {.attr = attr, .color = rgba, .color_format = cx(s, CX_SPI_SHADER_COL_FORMAT) & 15}; \
            w.exec = n == 64 ? ~0ull : (1ull << n) - 1, w.scc = 0; \
            for (uint32_t k = 0; k < users; k++) w.s[k] = sh(s, SH_SPI_SHADER_USER_DATA_PS_0 + k); \
            w.s[users] = 0;                          /* the primitive mask follows */ \
            run(&w, code, &io); \
            if (!io.color_done) die("the pixel shader ended without its export"); \
            if (to->has_color) \
                for (uint32_t k = 0; k < n; k++) \
                    for (uint32_t i = 0; i < samples; i++) \
                        if (at[k][2] >> i & 1) write_color(to, at[k][0], at[k][1], i, rgba[k]); \
            out->pixels += n, n = 0; \
        } \
    } while (0)
    for (int py = y0; py <= y1; py++)
        for (int px = x0; px <= x1; px++) {
            uint32_t covered = 0, passed = 0;
            float b[3];
            for (uint32_t k = 0; k <= samples; k++) {   // the samples, then the centre, where the shader runs
                float cxp = (float)px + 0.5f, cyp = (float)py + 0.5f;
                if (k < samples) {
                    uint32_t l = loc[k / 4] >> 8 * (k & 3);
                    cxp += (float)((int)((l & 15) ^ 8) - 8) / 16, cyp += (float)((int)((l >> 4 & 15) ^ 8) - 8) / 16;
                }
                b[1] = ((cxp - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (cyp - y[0])) / area;
                b[2] = ((x[1] - x[0]) * (cyp - y[0]) - (cxp - x[0]) * (y[1] - y[0])) / area, b[0] = 1 - b[1] - b[2];
                if (k == samples || b[0] < 0 || b[1] < 0 || b[2] < 0 || !(keep >> k & 1)) continue;
                float d = b[0] * z[0] + b[1] * z[1] + b[2] * z[2] + bias;
                if ((d < zmin && !(clip >> 26 & 1)) || (d > zmax && !(clip >> 27 & 1))) continue;
                if (!covered && (to->has_depth || to->has_stencil) && (expand || cx(s, CX_DB_DEPTH_CONTROL) & 3)) unclear(to, (uint32_t)px, (uint32_t)py);
                covered |= 1u << k;
                if (alpha == 0) continue;
                if (test_sample(s, to, front, (uint32_t)px, (uint32_t)py, k, fminf(zmax, fmaxf(zmin, d)))) passed |= 1u << k;
            }
            if (!passed) continue;
            float q = b[0] * iw[0] + b[1] * iw[1] + b[2] * iw[2];
            w.v[0][n] = u32(b[1] * iw[1] / q), w.v[1][n] = u32(b[2] * iw[2] / q);
            if (ena == 0x302) w.v[2][n] = u32((float)px + 0.5f), w.v[3][n] = u32((float)py + 0.5f);
            at[n][0] = (uint32_t)px, at[n][1] = (uint32_t)py, at[n++][2] = passed;
            if (n == 64) FLUSH();
        }
    FLUSH();
#undef FLUSH
}

static void draw(const Pm4State *s, uint32_t count, uint64_t indices, HostDraw *out) {
    if (cx(s, CX_VGT_SHADER_STAGES_EN) != 0x02012010 || cx(s, CX_VGT_ESGS_RING_ITEMSIZE) != 1 || cx(s, CX_VGT_GS_OUT_PRIM_TYPE) != 2)
        die("only NGG passthrough triangles in wave64");
    if (!s->uc_set[UC_VGT_PRIMITIVE_TYPE] || s->uc[UC_VGT_PRIMITIVE_TYPE] != 4 || s->instances != 1) die("one instance of a triangle list only");
    uint32_t users = sh(s, SH_SPI_SHADER_PGM_RSRC2_GS) >> 1 & 31, onchip = cx(s, CX_VGT_GS_ONCHIP_CNTL);
    uint32_t vmax = onchip & 2047, pmax = onchip >> 11 & 2047;
    uint64_t code = (uint64_t)sh(s, SH_SPI_SHADER_PGM_LO_ES) << 8 | (uint64_t)(sh(s, SH_SPI_SHADER_PGM_HI_ES) & 255) << 40;
    const uint32_t itype = s->uc_set[UC_VGT_INDEX_TYPE] ? s->uc[UC_VGT_INDEX_TYPE] & 3 : 0;
    const uint32_t isize = itype == 1 ? 4u : itype == 2 ? 1u : 2u;
    const uint8_t *ib = indices ? mem(indices, (uint64_t)count * isize) : NULL;
    static Vertex v[256];
    static Targets to;
    targets(s, &to);
    static Wave w;
    for (uint32_t i = 0; i + 2 < count;) {          // one subgroup at a time, with vertex reuse
        uint32_t index[256], nv = 0, np = 0, prim[256], got[256];
        for (; i + 2 < count && np < pmax && nv + 3 <= vmax; i += 3, np++) {
            prim[np] = 0;
            for (uint32_t k = 0; k < 3; k++) {
                uint32_t x = i + k, j = 0;
                if (ib) { x = 0; memcpy(&x, ib + (size_t)(i + k) * isize, isize); }
                while (j < nv && index[j] != x) j++;
                if (j == nv) index[nv++] = x;
                prim[np] |= j << 10 * k;
            }
        }
        memset(v, 0, sizeof v);
        memset(got, 0xff, sizeof got);
        uint32_t allocs = 0, waves = ((nv > np ? nv : np) + 63) / 64;
        for (uint32_t wave = 0; wave < waves; wave++) {
            uint32_t es = nv > wave * 64 ? nv - wave * 64 : 0, gs = np > wave * 64 ? np - wave * 64 : 0;
            es = es > 64 ? 64 : es, gs = gs > 64 ? 64 : gs;
            memset(&w, 0xcd, sizeof w);             // what the shader may not rely on is garbage
            w.scc = 0, w.exec = ~0ull;
            w.s[2] = nv << 12 | np << 22, w.s[3] = es | gs << 8 | wave << 24;
            for (uint32_t k = 0; k < users; k++) w.s[8 + k] = sh(s, SH_SPI_SHADER_USER_DATA_GS_0 + k);
            for (uint32_t l = 0; l < gs; l++) w.v[0][l] = prim[wave * 64 + l];
            for (uint32_t l = 0; l < es; l++) w.v[5][l] = index[wave * 64 + l];
            Io io = {.vertex = v + wave * 64, .prim = got + wave * 64};
            run(&w, code, &io);
            allocs += io.allocs;
            if (io.allocs && (wave || io.alloc != (nv | np << 12))) die("allocation message 0x%x of wave %u", io.alloc, wave);
        }
        if (allocs != 1) die("%u allocation messages in a subgroup", allocs);
        for (uint32_t k = 0; k < nv; k++) if (v[k].pos_done != 1) die("vertex %u exported %d positions", k, v[k].pos_done);
        for (uint32_t k = 0; k < np; k++) {
            if (got[k] != prim[k]) die("primitive %u exported as 0x%x", k, got[k]);
            const Vertex *t[3] = {&v[prim[k] & 1023], &v[prim[k] >> 10 & 1023], &v[prim[k] >> 20 & 1023]};
            triangle(s, &to, t, out);
        }
        out->vertices += nv, out->triangles += np;
    }
}

int (*host_compute)(const Pm4State *s, const uint32_t groups[3]);
int host_dispatch(const Pm4State *s, const uint32_t groups[3], uint64_t *texels, char *err, size_t errn) {
    err_text = err, err_size = errn;
    if (setjmp(stop)) return 0;
    const uint64_t code = (uint64_t)sh(s, SH_COMPUTE_PGM_LO) << 8 | (uint64_t)(sh(s, SH_COMPUTE_PGM_HI) & 255) << 40;
    const uint32_t *first = mem(code, 8);
    if (first[0] != 0xbe8c0300 || first[1] != 0xbe8d0382) return host_compute && host_compute(s, groups) ? 1 : -1;         // s_mov_b32 s12, s0; s_mov_b32 s13, 2: how copy.inc begins
    const uint32_t rsrc2 = sh(s, SH_COMPUTE_PGM_RSRC2), users = rsrc2 >> 1 & 31;
    if ((rsrc2 >> 7 & 7) != 3 || (rsrc2 >> 11 & 3) != 1 || sh(s, SH_COMPUTE_NUM_THREAD_X) != 8 || sh(s, SH_COMPUTE_NUM_THREAD_Y) != 8 || groups[2] != 1) die("the workgroup");
    static Wave w;
    for (uint32_t gy = 0; gy < groups[1]; gy++)
        for (uint32_t gx = 0; gx < groups[0]; gx++) {
            memset(&w, 0xcd, sizeof w);
            w.scc = 0, w.exec = ~0ull;
            for (uint32_t k = 0; k < users; k++) w.s[k] = sh(s, SH_COMPUTE_USER_DATA_0 + k);
            w.s[users] = gx, w.s[users + 1] = gy;
            for (uint32_t l = 0; l < 64; l++) w.v[0][l] = l & 7, w.v[1][l] = l >> 3;
            Io io = {0};
            run(&w, code, &io);
            for (uint32_t l = 0; l < 64; l++) *texels += w.exec >> l & 1;
        }
    return 1;
}

int host_draw(const Pm4State *s, uint32_t count, uint64_t indices, HostDraw *out, char *err, size_t errn) {
    err_text = err, err_size = errn;
    if (setjmp(stop)) return 0;
    draw(s, count, indices, out);
    return 1;
}
