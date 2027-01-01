#include "texel.h"

#include <string.h>

typedef enum { NONE, UNORM, SNORM, UINT, SINT, FLOAT, SRGB } Kind;
typedef struct { uint8_t bits[4], kind, bgr; } Layout;           // channels from the lowest bit up
#define N4(fmt, k) [PDIRECT_FORMAT_##fmt##_##k]
#define INTS(fmt, ...) N4(fmt, UINT) = {__VA_ARGS__, UINT, 0}, N4(fmt, SINT) = {__VA_ARGS__, SINT, 0}
#define NORMS(fmt, ...) N4(fmt, UNORM) = {__VA_ARGS__, UNORM, 0}, N4(fmt, SNORM) = {__VA_ARGS__, SNORM, 0}
#define B(...) {__VA_ARGS__}
static const Layout L[PDIRECT_FORMAT_COUNT_] = {
    NORMS(R8, B(8)), INTS(R8, B(8)), NORMS(R16, B(16)), INTS(R16, B(16)), INTS(R32, B(32)),
    NORMS(RG8, B(8, 8)), INTS(RG8, B(8, 8)), NORMS(RG16, B(16, 16)), INTS(RG16, B(16, 16)), INTS(RG32, B(32, 32)),
    NORMS(RGBA8, B(8, 8, 8, 8)), INTS(RGBA8, B(8, 8, 8, 8)), NORMS(RGBA16, B(16, 16, 16, 16)), INTS(RGBA16, B(16, 16, 16, 16)), INTS(RGBA32, B(32, 32, 32, 32)),
    [PDIRECT_FORMAT_R16_FLOAT] = {B(16), FLOAT, 0}, [PDIRECT_FORMAT_RG16_FLOAT] = {B(16, 16), FLOAT, 0}, [PDIRECT_FORMAT_RGBA16_FLOAT] = {B(16, 16, 16, 16), FLOAT, 0},
    [PDIRECT_FORMAT_R32_FLOAT] = {B(32), FLOAT, 0}, [PDIRECT_FORMAT_RG32_FLOAT] = {B(32, 32), FLOAT, 0}, [PDIRECT_FORMAT_RGBA32_FLOAT] = {B(32, 32, 32, 32), FLOAT, 0},
    [PDIRECT_FORMAT_R11G11B10_FLOAT] = {B(11, 11, 10), FLOAT, 0}, [PDIRECT_FORMAT_RGB9E5_FLOAT] = {B(9, 9, 9, 5), FLOAT, 0},
    [PDIRECT_FORMAT_RGBA8_SRGB] = {B(8, 8, 8, 8), SRGB, 0}, [PDIRECT_FORMAT_BGRA8_SRGB] = {B(8, 8, 8, 8), SRGB, 1}, [PDIRECT_FORMAT_BGRA8_UNORM] = {B(8, 8, 8, 8), UNORM, 1},
    [PDIRECT_FORMAT_RGB10A2_UNORM] = {B(10, 10, 10, 2), UNORM, 0}, [PDIRECT_FORMAT_RGB10A2_UINT] = {B(10, 10, 10, 2), UINT, 0},
    [PDIRECT_FORMAT_B5G6R5_UNORM] = {B(5, 6, 5), UNORM, 1}, [PDIRECT_FORMAT_B5G5R5A1_UNORM] = {B(5, 5, 5, 1), UNORM, 1},
    [PDIRECT_FORMAT_D16_UNORM] = {B(16), UNORM, 0}, [PDIRECT_FORMAT_D32_FLOAT] = {B(32), FLOAT, 0}, [PDIRECT_FORMAT_S8_UINT] = {B(8), UINT, 0},
};

static uint32_t u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static float linear(uint32_t code) {                             // sRGB: ((x + 0.055) / 1.055)^2.4, by a fifth root
    double x = code / 255.0;
    if (x <= 0.04045) return (float)(x / 12.92);
    x = (x + 0.055) / 1.055;
    double r = 1, t = x;
    for (int i = 0; i < 40; i++) r = (4 * r + t / (r * r * r * r)) / 5;
    return (float)(x * x * r * r);
}
// A small float: 5 exponent bits, m mantissa bits, and a sign for the 16-bit kind
static uint32_t small_to_float(uint32_t v, uint32_t m, int sign) {
    uint32_t s = sign ? v >> (m + 5) << 31 : 0, e = v >> m & 31, f = v & ((1u << m) - 1);
    if (e == 31) return s | 0x7f800000 | f << (23 - m);
    if (!e) return s | u32((float)f / (float)(1u << m) / 16384);
    return s | (e + 112) << 23 | f << (23 - m);
}
static uint32_t float_to_small(uint32_t u, uint32_t m, int sign, int nearest) {   // colour units round 16 bits to even, the rest to zero
    uint32_t s = u >> 31, a = u & 0x7fffffff, max = 31u << m;
    if (a > 0x7f800000) return (sign ? s << (m + 5) : 0) | max | 1u << (m - 1);
    if (s && !sign) return 0;
    s = sign ? s << (m + 5) : 0;
    if (a == 0x7f800000) return s | max;
    int e = (int)(a >> 23) - 112;
    uint32_t f = (a & 0x7fffff) | 0x800000, shift = 23 - m;
    if (e <= 0) shift += (uint32_t)(1 - e), e = 0;
    else f &= 0x7fffff;
    if (shift > 24) return s;
    uint32_t q = f >> shift, rest = f & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (nearest && (rest > half || (rest == half && q & 1))) q++;
    uint32_t v = ((uint32_t)e << m) + q;
    return s | (v >= max ? nearest ? max : max - 1 : v);
}

int texel_is_int(uint8_t f) { return f < PDIRECT_FORMAT_COUNT_ && (L[f].kind == UINT || L[f].kind == SINT); }

int texel_decode(uint8_t format, const void *raw, uint32_t out[4]) {
    if (format >= PDIRECT_FORMAT_COUNT_ || !L[format].kind) return 0;
    const Layout *l = &L[format];
    uint32_t bits = (uint32_t)l->bits[0] + l->bits[1] + l->bits[2] + l->bits[3], w[4] = {0}, at = 0, ch[4] = {0};
    memcpy(w, raw, bits / 8);
    for (int c = 0; c < 4 && l->bits[c]; at += l->bits[c++])
        ch[c] = w[at / 32] >> at % 32 & (l->bits[c] == 32 ? ~0u : (1u << l->bits[c]) - 1);
    out[0] = out[1] = out[2] = 0, out[3] = l->kind == UINT || l->kind == SINT ? 1 : u32(1);
    if (format == PDIRECT_FORMAT_RGB9E5_FLOAT) {
        float scale = f32((ch[3] + 127 - 24) << 23);
        for (int c = 0; c < 3; c++) out[c] = u32((float)ch[c] * scale);
        return 1;
    }
    for (int c = 0; c < 4 && l->bits[c]; c++) {
        uint32_t n = l->bits[c], v = ch[c], max = n == 32 ? ~0u : (1u << n) - 1;
        int32_t sv = (int32_t)(v << (32 - n)) >> (32 - n);
        switch (l->kind) {
        case UNORM: v = u32((float)v / (float)max); break;
        case SNORM: v = u32(sv == -(int32_t)(max / 2) - 1 ? -1 : (float)sv / (float)(max / 2)); break;
        case SINT: v = (uint32_t)sv; break;
        case SRGB: v = u32(c < 3 ? linear(v) : (float)v / 255); break;
        case FLOAT: v = n == 32 ? v : small_to_float(v, n == 16 ? 10 : n - 5, n == 16); break;
        default: break;
        }
        out[l->bgr && c < 3 ? 2 - c : c] = v;
    }
    return 1;
}

static float clamp(float v, float lo, float hi) { return v >= lo ? v <= hi ? v : hi : lo; }   // NaN becomes lo
static uint32_t round_half(float v) { return (uint32_t)(int32_t)(v < 0 ? v - 0.5f : v + 0.5f); }

int texel_encode(uint8_t format, const uint32_t in[4], void *raw) {
    if (format >= PDIRECT_FORMAT_COUNT_ || !L[format].kind || format == PDIRECT_FORMAT_RGB9E5_FLOAT) return 0;
    const Layout *l = &L[format];
    uint32_t w[4] = {0}, at = 0;
    for (int c = 0; c < 4 && l->bits[c]; at += l->bits[c++]) {
        uint32_t n = l->bits[c], max = n == 32 ? ~0u : (1u << n) - 1, v = in[l->bgr && c < 3 ? 2 - c : c];
        switch (l->kind) {
        case UNORM: v = (uint32_t)((double)clamp(f32(v), 0, 1) * max + 0.5); break;
        case SNORM: v = round_half(clamp(f32(v), -1, 1) * (float)(max / 2)) & max; break;
        case UINT: v = v > max ? max : v; break;
        case SINT: {
            int32_t hi = (int32_t)(max / 2), s = (int32_t)v;
            v = (uint32_t)(s > hi ? hi : s < -hi - 1 ? -hi - 1 : s) & max;
            break;
        }
        case SRGB: {
            float f = clamp(f32(v), 0, 1);
            if (c == 3) { v = (uint32_t)(f * 255 + 0.5f); break; }
            uint32_t lo = 0, hi = 255;                           // the code whose value is nearest
            while (lo < hi) {
                uint32_t mid = (lo + hi) / 2;
                if (linear(mid) < f) lo = mid + 1; else hi = mid;
            }
            v = lo && f - linear(lo - 1) < linear(lo) - f ? lo - 1 : lo;
            break;
        }
        case FLOAT: v = n == 32 ? v : float_to_small(v, n == 16 ? 10 : n - 5, n == 16, 1); break;
        default: break;
        }
        w[at / 32] |= v << at % 32;
    }
    memcpy(raw, w, at / 8);
    return 1;
}

static float factor(uint8_t f, int c, const float s[4], const float d[4], const float k[4]) {
    float inv = 0, v = 0;
    if (f == PDIRECT_BF_SRC_ALPHA_SATURATE) return c == 3 ? 1 : s[3] < 1 - d[3] ? s[3] : 1 - d[3];
    if (f >= PDIRECT_BF_CONST_COLOR) inv = !(f & 1), v = f <= PDIRECT_BF_INV_CONST_COLOR ? k[c] : k[3];
    else if (f <= PDIRECT_BF_ONE) return f;
    else inv = f & 1, v = f < 4 ? s[c] : f < 6 ? s[3] : f < 8 ? d[3] : d[c];
    return inv != 0 ? 1 - v : v;
}
void texel_blend(const PdirectBlend *b, int unorm, const float in[4], const float d[4], const float k[4], float out[4]) {
    float s[4];
    for (int c = 0; c < 4; c++) s[c] = unorm ? clamp(in[c], 0, 1) : in[c];
    for (int c = 0; c < 4; c++) {
        uint8_t op = c == 3 ? b->op_alpha : b->op;
        float x = s[c] * factor(c == 3 ? b->src_alpha : b->src, c, s, d, k), y = d[c] * factor(c == 3 ? b->dst_alpha : b->dst, c, s, d, k);
        out[c] = op == PDIRECT_BO_ADD ? x + y : op == PDIRECT_BO_SUBTRACT ? x - y : op == PDIRECT_BO_REV_SUBTRACT ? y - x : (op == PDIRECT_BO_MIN) == (s[c] < d[c]) ? s[c] : d[c];
    }
}

static const struct { BcBlock b[BC_BLOCKS]; } BC[PDIRECT_FORMAT_COUNT_] = {
#include "bc_blocks.inc"
};
const BcBlock *bc_blocks(uint8_t f) {
    if (f < PDIRECT_FORMAT_BC1_UNORM || f > PDIRECT_FORMAT_BC7_SRGB) return NULL;
    if (f == PDIRECT_FORMAT_BC1_SRGB || f == PDIRECT_FORMAT_BC2_SRGB || f == PDIRECT_FORMAT_BC3_SRGB || f == PDIRECT_FORMAT_BC7_SRGB) f--; // the same bits
    return BC[f].b;
}
void bc_texel(uint8_t f, const BcBlock *b, uint32_t t, uint32_t out[4]) {
    int srgb = f == PDIRECT_FORMAT_BC1_SRGB || f == PDIRECT_FORMAT_BC2_SRGB || f == PDIRECT_FORMAT_BC3_SRGB || f == PDIRECT_FORMAT_BC7_SRGB;
    for (int c = 0; c < 4; c++) {
        uint16_t v = b->px[t * 4 + (uint32_t)c];
        if (f == PDIRECT_FORMAT_BC6H_UFLOAT || f == PDIRECT_FORMAT_BC6H_SFLOAT) out[c] = small_to_float(v, 10, 1);
        else if (f == PDIRECT_FORMAT_BC4_SNORM || f == PDIRECT_FORMAT_BC5_SNORM) out[c] = u32((float)(int16_t)v / 127);
        else out[c] = u32(srgb && c < 3 ? linear(v) : (float)v / 255);
    }
}

// ---- what this console's texture unit returns, measured by the step `texels` ----

// Interpolation in 64ths, in full precision for one channel and rounded to 8 bits for colours
static float one_channel(const uint8_t *b, uint32_t t, int sign) {
    static const uint8_t W8[] = {0, 64, 9, 18, 27, 37, 46, 55}, W6[] = {0, 64, 13, 26, 38, 51};
    int e[2];
    for (int i = 0; i < 2; i++) e[i] = sign ? (int8_t)b[i] == -128 ? -127 : (int8_t)b[i] : b[i];
    uint64_t bits = 0;
    memcpy(&bits, b + 2, 6);
    const uint32_t k = bits >> 3 * t & 7;
    if (e[0] <= e[1] && k > 5) return k == 7 ? 1 : sign ? -1 : 0;
    const int w = (e[0] > e[1] ? W8 : W6)[k];
    return (float)(e[0] * (64 - w) + e[1] * w) / (sign ? 127 * 64.0f : 255 * 64.0f);
}
int texel_fetch(uint8_t f, const void *raw, uint32_t t, uint32_t out[4]) {
    const uint8_t *b = raw;
    const int srgb = f == PDIRECT_FORMAT_RGBA8_SRGB || f == PDIRECT_FORMAT_BGRA8_SRGB || f == PDIRECT_FORMAT_BC1_SRGB || f == PDIRECT_FORMAT_BC2_SRGB || f == PDIRECT_FORMAT_BC3_SRGB || f == PDIRECT_FORMAT_BC7_SRGB;
    const BcBlock *sample = bc_blocks(f);
    if (!sample) {
        if (!texel_decode(f, raw, out)) return 0;
    } else if (f <= PDIRECT_FORMAT_BC3_SRGB) {
        const int bc1 = f <= PDIRECT_FORMAT_BC1_SRGB, bc3 = f >= PDIRECT_FORMAT_BC3_UNORM;
        const uint8_t *q = bc1 ? b : b + 8;
        const uint32_t c[2] = {q[0] | (uint32_t)q[1] << 8, q[2] | (uint32_t)q[3] << 8}, k = q[4 + t / 4] >> t % 4 * 2 & 3, three = bc1 && c[0] <= c[1];
        const uint32_t w = k < 2 ? k * 64 : three ? 32 : k == 2 ? 21 : 43;
        for (int i = 0; i < 3; i++) {
            uint32_t e[2];
            for (int n = 0; n < 2; n++) e[n] = i == 0 ? c[n] >> 11 << 3 | c[n] >> 13 : i == 1 ? (c[n] >> 5 & 63) << 2 | (c[n] >> 9 & 3) : (c[n] & 31) << 3 | (c[n] >> 2 & 7);
            const uint32_t v = three && k == 3 ? 0 : (e[0] * (64 - w) + e[1] * w + 32) >> 6;
            out[i] = u32(srgb ? linear(v) : (float)v / 255);
        }
        out[3] = u32(bc1 ? three && k == 3 ? 0 : 1 : bc3 ? (float)(int)(one_channel(b, t, 0) * 255 + 0.5f) / 255 : (float)(b[t / 2] >> t % 2 * 4 & 15) / 15);
    } else if (f <= PDIRECT_FORMAT_BC5_SNORM) {
        const int sign = f == PDIRECT_FORMAT_BC4_SNORM || f == PDIRECT_FORMAT_BC5_SNORM;
        out[0] = u32(one_channel(b, t, sign)), out[1] = f >= PDIRECT_FORMAT_BC5_UNORM ? u32(one_channel(b + 8, t, sign)) : 0, out[2] = 0, out[3] = u32(1);
    } else {
        int k = 0;
        while (k < BC_BLOCKS && memcmp(sample[k].raw, raw, 16)) k++;
        if (k == BC_BLOCKS) return 0;
        bc_texel(f, &sample[k], t, out);
    }
    for (int i = 0; srgb && i < 3; i++) out[i] = (out[i] + 0x8000) & 0xffff0000;   // 8 significant bits
    return 1;
}

static int wrapped(uint32_t wrap, int i, int size) {
    const int m = i % size + (i % size < 0 ? size : 0), odd = (i - m) / size & 1;
    switch (wrap) {
    case PDIRECT_WRAP: return m;
    case PDIRECT_MIRROR: return odd ? size - 1 - m : m;
    case PDIRECT_MIRROR_ONCE: i = i < 0 ? -1 - i : i; break;
    case PDIRECT_CLAMP_BORDER: return i < 0 || i >= size ? -1 : i;
    default: break;
    }
    return i < 0 ? 0 : i >= size ? size - 1 : i;
}
void texel_coord(uint32_t wrap, int linear, float at, int size, int texel[2], float *weight) {
    const float x = at * (float)size - (linear ? 0.5f : 0);
    const int i = (int)x - (x < (float)(int)x);
    *weight = linear ? (float)(int)((x - (float)i) * 256 + 0.5f) / 256 : 0;
    texel[0] = wrapped(wrap, i, size), texel[1] = wrapped(wrap, i + linear, size);
}
