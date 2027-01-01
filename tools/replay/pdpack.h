// Binary shader pack (.pdpack) loaded by the offline replay runner on PC and PS5.
#pragma once

#include <stdint.h>

#define PDPACK_MAGIC "PAGCP01"

typedef struct {
    char     magic[8];      // "PAGCP01\0"
    uint32_t count;
    uint32_t flags;
} PdpackHeader;

typedef struct {
    uint8_t  key[32];       // SHA-256 of NVN2 control + trimmed code
    uint32_t stage;         // PDIRECT_NVN2_STAGE_*
    uint32_t color_format;  // FS SPI_SHADER_COL_FORMAT; else 0
    uint32_t instance_rate; // VS instance-rate attribute mask; else 0
    uint32_t alpha_func;    // FS NVN alpha compare func; else 0
    uint32_t agcsh_off;     // file byte offset of .agcsh blob (16-byte aligned)
    uint32_t agcsh_size;
    uint32_t storage_off;   // file byte offset of PdirectNvn2Storage[storage_count]
    uint32_t storage_count;
    uint8_t  cs_push_dwords; // vertex shaders with has_reads: bits 0 to 7 of the attributes the shader reads
    uint8_t  cs_uniforms;    // and bits 8 to 15
    uint8_t  cs_storages;
    uint8_t  cs_textures;
    uint8_t  cs_images;
    uint8_t  has_task;      // mesh shader compiled with task 1
    uint8_t  cull;          // vertex shader compiled with cull 1
    uint8_t  has_reads;     // 1: see cs_push_dwords
} PdpackEntry;

// A game leaves the state of attributes that the shader does not read as it was. What they do makes no other shader.
static inline int pdpack_rate_fits(const PdpackEntry *e, uint32_t rate) {
    const uint32_t reads = e->has_reads ? e->cs_push_dwords | (uint32_t)e->cs_uniforms << 8 : 0xffffffffu;
    return !((e->instance_rate ^ rate) & reads);
}

_Static_assert(sizeof(PdpackHeader) == 16, "PdpackHeader size");
_Static_assert(sizeof(PdpackEntry) == 72, "PdpackEntry size");
