// Clean-room wire-format definitions for zstd-compressed NVN2 capture streams (version 1).
// Uses pdirect/nvn2_oplog.h directly for all NVN2 object and op-log layouts.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "pdirect/nvn2_oplog.h"

#define CAP_MAGIC   0x3150414357424b4dULL
#define CAP_VERSION 1u

#define CAP_GPU_VA_BASE 0x8000000000ULL
#define CAP_GPU_VA_SIZE (64ULL << 30)
#define CAP_VPOOL_PAGE  0x10000ULL

static inline int cap_addr_is_gpu_only(uint64_t addr) {
    return (addr - CAP_GPU_VA_BASE) < CAP_GPU_VA_SIZE;
}

typedef enum {
    CAP_META      = 1,
    CAP_MEM       = 2,
    CAP_ZERO      = 3,
    CAP_POOL_INIT = 4,
    CAP_POOL_FINI = 5,
    CAP_MAPV      = 6,
    CAP_TEXREG    = 7,
    CAP_SAMPREG   = 8,
    CAP_TEXREL    = 9,
    CAP_PROGREL   = 10,
    CAP_SUBMIT    = 11,
    CAP_PRESENT   = 12,
    CAP_WTEX      = 13,
    CAP_GWRITTEN  = 14,
    CAP_FINISH    = 15,
    CAP_FRAME     = 16,
    CAP_END       = 17,
    CAP_GPUMEM    = 18,
    CAP_SPARSE    = 19,
    CAP_WIMG      = 20,
    CAP_LAST      = CAP_WIMG
} CapRecType;

typedef PdirectNvn2OpHdr CapOpHdr;

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
} CapFileHdr;

typedef struct {
    uint32_t type;
    uint32_t pad;
    uint64_t size;
} CapHdr;

typedef struct {
    uint64_t magic;
    uint32_t version, depth_minus_w;
    uint64_t first_frame, frames;
    uint64_t heap_base, unused;
    uint64_t alias_base, stack_base;
} CapMeta;

typedef struct {
    int32_t        id;
    int32_t        has_view;
    PdirectNvn2Tex    t;
    PdirectNvn2View   v;
} CapTexReg;

typedef struct {
    PdirectNvn2Tex t;
    int32_t     has_crop;
    int32_t     crop[4];
} CapPresent;

typedef struct {
    PdirectNvn2Tex        t;
    int32_t            has_view, pad;
    PdirectNvn2View       v;
    PdirectNvn2CopyRegion r;
    uint64_t           row, img, bytes;
} CapWtex;

typedef struct {
    PdirectNvn2Tex t;
    uint32_t    format, level, layer, nlayers;
    uint64_t    bytes;
} CapWimg;

typedef struct {
    uint64_t physical_pool;
    int64_t  physical_offset;
    int64_t  virtual_offset;
    uint64_t size;
    int32_t  storage_class;
    uint32_t padding;
} CapMappingReq;

_Static_assert(sizeof(CapFileHdr) == 16, "CapFileHdr size");
_Static_assert(sizeof(CapHdr) == 16, "CapHdr size");
_Static_assert(sizeof(CapMeta) == 64, "CapMeta size");
_Static_assert(sizeof(CapMappingReq) == 40, "CapMappingReq size");
_Static_assert(sizeof(PdirectNvn2Pool) == 48, "PdirectNvn2Pool size");
_Static_assert(sizeof(PdirectNvn2Tex) == 128, "PdirectNvn2Tex size");
_Static_assert(sizeof(PdirectNvn2View) == 16, "PdirectNvn2View size");
_Static_assert(sizeof(PdirectNvn2SampPar) == 44, "PdirectNvn2SampPar size");
_Static_assert(sizeof(PdirectNvn2Prog) == 112, "PdirectNvn2Prog size");
_Static_assert(sizeof(CapTexReg) == 152, "CapTexReg size");
_Static_assert(sizeof(CapPresent) == 152, "CapPresent size");
_Static_assert(sizeof(CapWtex) == 200, "CapWtex size");
_Static_assert(sizeof(CapWimg) == 152, "CapWimg size");

const char *cap_rec_name(uint32_t type);
const char *cap_op_name(uint32_t op);
const char *cap_target_name(int32_t target);
const char *cap_prim_name(int32_t prim);
const char *cap_stage_name(int32_t stage);
