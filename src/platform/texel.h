// One element of every format to and from what a shader sees: four 32-bit floats, or integers for the integer formats.
// For the software GPU and for the probes that check the real one. BC formats: only the sample blocks of bc_blocks.inc.
#pragma once
#include <stdint.h>

#include "pdirect/pdirect.h"

int texel_decode(uint8_t format, const void *raw, uint32_t rgba[4]);   // 0 for BC and depth with stencil
int texel_encode(uint8_t format, const uint32_t rgba[4], void *raw);
int texel_is_int(uint8_t format);

// What the console's texture unit returns for a view with the format's own channels, bit for bit; t: which texel of a block.
// 0 if unknown: BC6H and BC7 blocks are decoded by looking them up among the samples of bc_blocks.inc
int texel_fetch(uint8_t format, const void *raw, uint32_t t, uint32_t rgba[4]);

// Where a sampler looks along one axis: two texels and the second one's weight. -1 is the border.
void texel_coord(uint32_t wrap, int linear, float at, int size, int texel[2], float *weight);

// The blend equation, in full precision. unorm: the source is clamped to 0..1 first
void texel_blend(const PdirectBlend *b, int unorm, const float src[4], const float dst[4], const float constant[4], float out[4]);

enum { BC_BLOCKS = 32 };
typedef struct { uint8_t raw[16]; uint16_t px[64]; } BcBlock;
const BcBlock *bc_blocks(uint8_t format);                              // BC_BLOCKS of them; NULL if it is no BC format
void bc_texel(uint8_t format, const BcBlock *b, uint32_t texel, uint32_t rgba[4]);   // as Mesa's C code decodes them
