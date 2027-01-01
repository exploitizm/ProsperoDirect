// A capture made ready for the player: plain records, uncompressed, with everything looked up that needs the game's own objects.
// tools/replay/cook.c writes it on the PC; player.c reads it on the PC and on the console. Such files hold game data: never in git.
#pragma once
#include <stdint.h>

#include "pdirect/nvn2.h"

#define COOKED_MAGIC 0x3230524347415021ull
typedef struct {
    uint64_t magic, first_frame, frames;
    uint32_t minus_w, textures, programs, pad;                           // textures, programs: how many TEX and PROG records there are
    uint64_t loop_at, bytes;                                             // where the first submission's records begin, and all end
    uint64_t zero;
} CookedHeader;
_Static_assert(sizeof(CookedHeader) == 64, "all records start at multiples of 16");
typedef struct { uint32_t type, pad; uint64_t bytes; } CookedRecord;     // bytes follow, then zeros up to a multiple of 16
typedef enum {
    COOKED_END, COOKED_POOL, COOKED_MEM, COOKED_ZERO, COOKED_VIRTUAL, COOKED_TEXREG, COOKED_SAMPREG, COOKED_TEXREL, COOKED_WTEX, COOKED_WIMG,
    COOKED_PAGE, COOKED_FLAT, COOKED_WRITTEN, COOKED_TEX, COOKED_PROG, COOKED_SUBMIT, COOKED_PRESENT, COOKED_FRAME,
} CookedType;

enum { POOL_LAZY = 1, POOL_GPU_ONLY = 2 };                               // lazy: backed by memory only once data comes for it
typedef struct { uint64_t guest, bytes; uint32_t flags, pad; } CookedPool;
typedef struct { uint64_t guest, bytes; } CookedRange;                   // MEM: the bytes follow
typedef struct { uint64_t guest, physical, bytes; } CookedVirtual;       // many in a record
typedef struct { uint32_t index, has_view; PdirectNvn2Tex t; PdirectNvn2View v; } CookedTexReg; // many in a record
typedef struct { uint32_t index; PdirectNvn2SampPar p; } CookedSampReg;
typedef struct { PdirectNvn2Tex t; PdirectNvn2View v; PdirectNvn2CopyRegion r; uint32_t has_view, format, level, layer, layers; uint64_t row, image, bytes; } CookedTexels; // WTEX, WIMG
typedef struct { uint64_t physical; uint32_t sub, format; } CookedPage;  // PAGE: 64 KiB in rows follow; FLAT: one element of 16 bytes
typedef struct { uint32_t index, pad; PdirectNvn2Tex t; } CookedTex;
typedef struct { uint32_t index, stages; PdirectNvn2Prog p; uint8_t key[PDIRECT_NVN2_STAGE_COUNT][32]; uint32_t at[PDIRECT_NVN2_STAGE_COUNT], bytes[PDIRECT_NVN2_STAGE_COUNT]; } CookedProg; // constants follow
typedef struct { uint32_t logs, pad; } CookedSubmit;                     // then each log's size in 8 bytes, then the logs; pointers in them are an index + 1

// Calls fn for each pointer to a texture (program 0) or a program in a log.
static inline void cooked_pointers(uint8_t *log, uint64_t bytes, void (*fn)(void *ctx, uint8_t *at, int program), void *ctx) {
    for (uint64_t at = 0; at + sizeof(PdirectNvn2OpHdr) <= bytes;) {
        const PdirectNvn2OpHdr *h = (const void *)(log + at);
        uint8_t *a = log + at + sizeof *h;
        if (h->op == PDIRECT_NVN2_OP_END || h->size < sizeof *h || at + h->size > bytes) return;
        switch (h->op) {
        case PDIRECT_NVN2_OP_BIND_PROGRAM: fn(ctx, a, 1); break;
        case PDIRECT_NVN2_OP_SET_RT:
            for (int i = 0; i < 8; i++)
                if (i < ((const PdirectNvn2OpSetRt *)(const void *)a)->n) fn(ctx, a + offsetof(PdirectNvn2OpSetRt, color) + i * 8, 0);
            fn(ctx, a + offsetof(PdirectNvn2OpSetRt, depth), 0);
            break;
        case PDIRECT_NVN2_OP_COPY_B2T: case PDIRECT_NVN2_OP_COPY_T2B: fn(ctx, a + offsetof(PdirectNvn2OpCopyB2t, tex), 0); break;
        case PDIRECT_NVN2_OP_COPY_T2T: fn(ctx, a + offsetof(PdirectNvn2OpCopyT2t, src), 0), fn(ctx, a + offsetof(PdirectNvn2OpCopyT2t, dst), 0); break;
        case PDIRECT_NVN2_OP_CLEAR_TEX: fn(ctx, a + offsetof(PdirectNvn2OpClearTex, tex), 0); break;
        default: break;
        }
        at += (h->size + 7u) & ~7u;
    }
}
