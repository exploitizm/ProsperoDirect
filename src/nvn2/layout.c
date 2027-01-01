// The game's side of a texture: NVN2's block-linear and pitch storage. The table of formats and the sizes of levels are after nvn_tex.c of d2r-mobile /
// MacNativeGames (MIT, Copyright (c) 2026 jhaizhou), which is itself based on deko3d's dk_image.cpp (zlib licence, Copyright (C) 2018-2020 fincs).
// This is an altered version of both; third_party/NOTICES.md has the licences. A GOB is 64 bytes x 8 rows; a block is one GOB wide, 2^tile_h GOBs high and 2^tile_d deep; blocks fill a level in rows.
#include "internal.h"

#include <string.h>

Block nvn2_block(int f) {
    static const uint8_t ASTC[14][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
    if (f >= 0x79 && f <= 0x94) return (Block){16, ASTC[(f - 0x79) % 14][0], ASTC[(f - 0x79) % 14][1]};
    if (f >= 0x41 && f <= 0x50) {
        const int half = f == 0x41 || f == 0x42 || f == 0x45 || f == 0x46 || f == 0x49 || f == 0x4a;
        return (Block){half ? 8 : 16, 4, 4};
    }
    static const uint8_t STEP[][2] = {   // the last format of a run, its bytes
        {0x04, 1}, {0x09, 2}, {0x0c, 4}, {0x10, 2}, {0x15, 4}, {0x18, 8}, {0x1c, 3}, {0x21, 6}, {0x24, 12}, {0x28, 4}, {0x2d, 8}, {0x30, 16},
        {0x31, 1}, {0x32, 2}, {0x35, 4}, {0x36, 8}, {0x38, 4}, {0x3c, 2}, {0x40, 4}, {0x68, 0}, {0x70, 4}, {0x75, 8}, {0x78, 16}, {0x94, 0}, {0x98, 2}, {0x9c, 4}};
    if (f > 0)
        for (size_t i = 0; i < sizeof STEP / sizeof *STEP; i++)
            if (f <= STEP[i][0]) return (Block){STEP[i][1], 1, 1};
    return (Block){0, 1, 1};
}

int nvn2_is_linear(const PdirectNvn2TexDesc *d) { return (d->flags & (PDIRECT_NVN2_TEX_LINEAR | PDIRECT_NVN2_TEX_LINEAR_RT)) != 0; }
uint32_t nvn2_linear_stride(const PdirectNvn2TexDesc *d) {
    const Block b = nvn2_block(d->format);
    const uint32_t align = d->flags & PDIRECT_NVN2_TEX_LINEAR_RT ? 128 : 32;
    return d->stride ? d->stride : ((d->width + b.bw - 1) / b.bw * b.bytes + align - 1) & ~(align - 1);
}

static uint32_t shrink(uint32_t v, uint32_t level) { return v >> level ? v >> level : 1; }
static uint32_t height_of(const PdirectNvn2TexDesc *d) { return d->target == PDIRECT_NVN2_TARGET_1D || d->target == PDIRECT_NVN2_TARGET_1D_ARRAY ? 1 : d->height; }
uint32_t nvn2_layers(const PdirectNvn2TexDesc *d) {
    switch (d->target) {
    case PDIRECT_NVN2_TARGET_1D_ARRAY: return d->height ? d->height : 1;
    case PDIRECT_NVN2_TARGET_2D_ARRAY: case PDIRECT_NVN2_TARGET_2D_MS_ARRAY: case PDIRECT_NVN2_TARGET_CUBEMAP_ARRAY: return d->depth ? d->depth : 1;
    case PDIRECT_NVN2_TARGET_CUBEMAP: return 6;
    default: return 1;
    }
}

int nvn2_level(const PdirectNvn2TexDesc *d, const PdirectNvn2TexLayout *l, uint32_t level, Level *out) {
    const Block b = nvn2_block(d->format);
    if (!b.bytes || d->samples > 1) return 0;
    uint64_t at = 0;
    for (uint32_t i = 0;; i++) {
        const uint32_t rows = (shrink(height_of(d), i) + b.bh - 1) / b.bh, slices = d->target == PDIRECT_NVN2_TARGET_3D ? shrink(d->depth, i) : 1;
        uint32_t th = l->tileH, td = l->tileD;
        while (th && (8u << (th - 1)) >= rows) th--;                     // a smaller level gets smaller blocks
        while (td && (1u << (td - 1)) >= slices) td--;
        *out = (Level){at, (shrink(d->width, i) + b.bw - 1) / b.bw * b.bytes, rows, slices, (uint8_t)th, (uint8_t)td};
        if (i == level) return 1;
        at += (uint64_t)((out->row_bytes + 63) / 64) * ((rows + (8u << th) - 1) / (8u << th)) * ((slices + (1u << td) - 1) >> td) << (9 + th + td);
    }
}

// Where 16 bytes lie in a GOB. Switch 2 swaps bits 5 and 6 against the Switch (MIT, docs/research.md, section 5).
static uint32_t in_gob(uint32_t x, uint32_t y) {
    return (x % 64 / 32) * 256 + (y % 8 / 4) * 128 + (x % 32 / 16) * 64 + (y % 4 / 2) * 32 + (y % 2) * 16;
}
uint64_t nvn2_level_bytes(const Level *l) {
    return (uint64_t)((l->row_bytes + 63) / 64) * ((l->rows + (8u << l->tile_h) - 1) / (8u << l->tile_h)) * ((l->slices + (1u << l->tile_d) - 1) >> l->tile_d) << (9 + l->tile_h + l->tile_d);
}
void nvn2_untile_part(const Level *l, uint32_t slice, const uint8_t *from, uint32_t x0, uint32_t y0, uint32_t bytes, uint32_t count, uint8_t *rows, uint32_t pitch) {
    const uint32_t bh = 1u << l->tile_h, bd = 1u << l->tile_d, across = (l->row_bytes + 63) / 64;
    const uint64_t block = 512ull * bh * bd, per_slice = (uint64_t)across * ((l->rows + 8 * bh - 1) / (8 * bh)) * block;
    from += slice / bd * per_slice + (uint64_t)(slice % bd) * bh * 512;
    for (uint32_t y = y0; y < y0 + count; y++) {
        const uint8_t *row = from + (uint64_t)(y / (8 * bh)) * across * block + (uint64_t)(y % (8 * bh) / 8) * 512;
        uint8_t *to = rows + (uint64_t)(y - y0) * pitch;
        const uint8_t *line = row + (uint64_t)(x0 / 64) * block + in_gob(0, y);
        uint32_t x = x0;
        const uint32_t end = x0 + bytes;
        for (; x % 64 == 0 && x + 64 <= end; x += 64, to += 64, line += block)   // whole blocks: four pieces of a row, always at the same places
            memcpy(to, line, 16), memcpy(to + 16, line + 64, 16), memcpy(to + 32, line + 256, 16), memcpy(to + 48, line + 320, 16);
        for (uint32_t part; x < end; x += part, to += part) {
            part = 16 - x % 16 < end - x ? 16 - x % 16 : end - x;
            memcpy(to, row + (uint64_t)(x / 64) * block + in_gob(x, y) + x % 16, part);
        }
    }
}
void nvn2_tile_part(const Level *l, uint32_t slice, uint8_t *to, uint32_t x0, uint32_t y0, uint32_t bytes, uint32_t count, const uint8_t *rows, uint32_t pitch) {
    const uint32_t bh = 1u << l->tile_h, bd = 1u << l->tile_d, across = (l->row_bytes + 63) / 64;
    const uint64_t block = 512ull * bh * bd, per_slice = (uint64_t)across * ((l->rows + 8 * bh - 1) / (8 * bh)) * block;
    to += slice / bd * per_slice + (uint64_t)(slice % bd) * bh * 512;
    for (uint32_t y = y0; y < y0 + count; y++) {
        uint8_t *row = to + (uint64_t)(y / (8 * bh)) * across * block + (uint64_t)(y % (8 * bh) / 8) * 512;
        const uint8_t *from = rows + (uint64_t)(y - y0) * pitch;
        for (uint32_t x = x0, part; x < x0 + bytes; x += part, from += part) {
            part = 16 - x % 16 < x0 + bytes - x ? 16 - x % 16 : x0 + bytes - x;
            memcpy(row + (uint64_t)(x / 64) * block + in_gob(x, y) + x % 16, from, part);
        }
    }
}
void nvn2_untile(const Level *l, uint32_t slice, const uint8_t *from, uint8_t *rows, uint32_t pitch) {
    nvn2_untile_part(l, slice, from, 0, 0, l->row_bytes, l->rows, rows, pitch);
}
