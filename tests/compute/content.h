// What the compute tests read, the same for the reference device (tools/ref/vk_compute.c) and the console (probes/compute.c).
// Bindings of set 0: 0 the constants, 1 the input words, 2 the output words, 4 to 14 the images below.
#pragma once
#include <stdint.h>
#include <string.h>

typedef struct {
    char name[40];
    uint32_t spirv, spirv_bytes, agcsh, agcsh_bytes, expect;   // byte offsets in the file; expect: out_words words
    uint32_t out_words, groups[3];
    uint32_t compare;                // CompareKind
    float tolerance;
    uint32_t wave;                   // 0 any, 32: the reference must have run it with 32 threads, too
    uint32_t reserved[4];
} ComputeTest;                       // 104 bytes
typedef struct { uint32_t magic, count, tests, bytes; } ComputeFile;       // tests: offset of ComputeTest[count]
enum { COMPUTE_MAGIC = 0x504d4350, IN_WORDS = 4096, CONST_WORDS = 1024, OUT_WORDS_MAX = 65536 };
enum { CMP_EXACT, CMP_FLOAT, CMP_HALVES };   // FLOAT: NaN equals NaN, else |a - b| <= tolerance * max(1, |b|)
// HALVES: each 16-bit half may be one step off. Only for packing to 16 bits: Vulkan lets packHalf2x16 round either way (the
// console rounds toward zero, Lavapipe to nearest), and Lavapipe misses the nearest value of a 2x16 norm now and then.

static inline uint32_t mix(uint32_t x) { x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu; return x ^ x >> 16; }
static inline uint32_t as_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// Words 0-1023: floats of magnitude 2^-6 to 2^6, either sign. 1024-2047: random bits. 2048-3071: small integers, -128 to 127.
// 3072-3583: special floats. 3584-4095: floats in 0 to 1.
static inline uint32_t input_word(uint32_t i) {
    static const uint32_t SPECIAL[16] = {0, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f7fffff,
                                         0x00800000, 0x3f000000, 0x3effffff, 0x3fc00000, 0x40200000, 0xc0200000, 0x4b000001, 0x33800000};
    const uint32_t r = mix(i + 1);
    if (i < 1024) return (r & 0x80000000) | (121 + (r >> 23 & 255) % 12) << 23 | (r & 0x7fffff);
    if (i < 2048) return r;
    if (i < 3072) return (uint32_t)((int32_t)(r & 255) - 128);
    if (i < 3584) return SPECIAL[(r >> 4) & 15];
    return as_bits((float)(r >> 8) / 16777216.0f);
}

typedef enum { IMG_2D, IMG_2D_ARRAY, IMG_3D, IMG_CUBE, IMG_CUBE_ARRAY } ImageShape;
typedef enum { TEX_RGBA8, TEX_DEPTH, TEX_R32UI } ImageKind;
typedef struct { uint8_t binding, shape, kind, storage, size, layers, mips, linear, clamp; } TestImage;
static const TestImage IMAGES[] = {
    {4, IMG_2D, TEX_RGBA8, 0, 64, 1, 7, 1, 0}, {5, IMG_2D_ARRAY, TEX_RGBA8, 0, 32, 4, 6, 0, 1}, {6, IMG_3D, TEX_RGBA8, 0, 16, 16, 1, 1, 1},
    {7, IMG_CUBE, TEX_RGBA8, 0, 16, 6, 5, 1, 1}, {8, IMG_CUBE_ARRAY, TEX_RGBA8, 0, 16, 12, 5, 1, 1}, {9, IMG_2D, TEX_DEPTH, 0, 32, 1, 1, 0, 1},
    {10, IMG_2D_ARRAY, TEX_DEPTH, 0, 32, 4, 1, 0, 1}, {11, IMG_2D, TEX_R32UI, 0, 32, 1, 1, 0, 1}, {12, IMG_2D, TEX_R32UI, 1, 32, 1, 1, 0, 1},
    {13, IMG_2D, TEX_RGBA8, 1, 32, 1, 1, 0, 1}, {14, IMG_3D, TEX_R32UI, 1, 8, 8, 1, 0, 1},
};
enum { IMAGE_COUNT = sizeof IMAGES / sizeof *IMAGES };
static inline uint32_t mip_size(const TestImage *m, uint32_t mip) { uint32_t n = m->size >> mip; return n ? n : 1; }

// One texel as 32 bits. Colours change slowly in space, so that a little filtering error stays little, but differ by mip and layer.
static inline uint32_t texel(const TestImage *m, uint32_t mip, uint32_t x, uint32_t y, uint32_t z) {
    if (m->kind == TEX_R32UI) return mix(x | y << 8 | z << 16 | (uint32_t)m->binding << 24);
    const uint32_t n = mip_size(m, mip);
    if (m->kind == TEX_DEPTH) return as_bits((float)(mix(x | y << 8 | z << 16) >> 12) / 1048576.0f);
    const uint32_t r = (x * 2 + 1) * 100 / n, g = (y * 2 + 1) * 100 / n;
    return r | g << 8 | (40 + mip * 25) << 16 | (30 + z * 17) << 24;
}
