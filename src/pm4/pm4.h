// PM4 for gfx1013: packet encoding, and a decoder that checks a command stream before the GPU sees it.
// Opcodes and field positions are from Mesa's src/amd/common/sid.h and src/amd/registers (MIT, third_party/NOTICES.md).
#pragma once
#include <stdint.h>
#include <stdio.h>

enum {
    PKT_NOP = 0x10, PKT_SET_BASE = 0x11, PKT_CLEAR_STATE = 0x12, PKT_INDEX_BUFFER_SIZE = 0x13, PKT_DISPATCH_DIRECT = 0x15,
    PKT_DISPATCH_INDIRECT = 0x16, PKT_DRAW_INDIRECT = 0x24, PKT_DRAW_INDEX_INDIRECT = 0x25, PKT_INDEX_BASE = 0x26,
    PKT_DRAW_INDEX_2 = 0x27, PKT_CONTEXT_CONTROL = 0x28, PKT_INDEX_TYPE = 0x2a, PKT_DRAW_INDIRECT_MULTI = 0x2c, PKT_DRAW_INDEX_AUTO = 0x2d,
    PKT_NUM_INSTANCES = 0x2f, PKT_DRAW_INDEX_OFFSET_2 = 0x35, PKT_WRITE_DATA = 0x37, PKT_DRAW_INDEX_INDIRECT_MULTI = 0x38, PKT_WAIT_REG_MEM = 0x3c,
    PKT_INDIRECT_BUFFER = 0x3f, PKT_COPY_DATA = 0x40, PKT_PFP_SYNC_ME = 0x42, PKT_EVENT_WRITE = 0x46,
    PKT_RELEASE_MEM = 0x49, PKT_DMA_DATA = 0x50, PKT_ACQUIRE_MEM = 0x58, PKT_SET_CONTEXT_REG = 0x69,
    PKT_SET_SH_REG = 0x76, PKT_SET_UCONFIG_REG = 0x79, PKT_SET_UCONFIG_REG_INDEX = 0x7a, PKT_WAIT_REG_MEM64 = 0x93,
    PKT_SET_SH_REG_INDEX = 0x9b,
};
// n = dwords after the header, at least 1
#define PKT3(op, n) (0xc0000000u | (((uint32_t)(n) - 1) & 0x3fff) << 16 | (uint32_t)(op) << 8)
#define PKT3_COMPUTE 2u                          // shader type bit, for dispatches and compute registers
#define PKT_NOP1 0xffff1000u                     // a NOP that is only its header

typedef struct {
    uint32_t op, at, len;                        // len counts the header
    const uint32_t *body;                        // the len - 1 dwords after it
} Pkt;
// 1 and the packet at *at, which then moves past it; 0 at the end; -1 if it does not fit in n
int pm4_next(const uint32_t *w, uint32_t n, uint32_t *at, Pkt *p);
const char *pm4_op_name(uint32_t op);            // NULL if unknown

enum { SPACE_CX = 1, SPACE_SH, SPACE_UC };
const char *pm4_reg_name(int space, uint32_t reg);   // NULL if the database has no such register
void pm4_dump_reg(FILE *f, int space, uint32_t reg, uint32_t value);
void pm4_dump(FILE *f, const uint32_t *w, uint32_t n);

// What the GPU's registers hold after a stream, as far as the stream set them
typedef struct {
    uint32_t cx[0x400], sh[0x400], uc[0x4000];
    uint8_t cx_set[0x400], sh_set[0x400], uc_set[0x4000];
    uint32_t index_base[2], index_count, instances, draws, dispatches, rolls;
    int rolled;                                  // a context register was set since the last draw
} Pm4State;
void pm4_apply(Pm4State *s, const Pkt *p);

// Every packet must be one this library emits, whole, with registers that exist and memory that `mapped` accepts.
// mapped may be NULL. Returns 1, or 0 with the reason in err.
typedef int (*Pm4Mapped)(void *ctx, uint64_t address, uint64_t size);
int pm4_check(const uint32_t *w, uint32_t n, Pm4Mapped mapped, void *ctx, char *err, size_t errn);
