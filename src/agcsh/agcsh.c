// The .agcsh reader: format in include/pdirect/agcsh.h.
#include "pdirect/agcsh.h"
#include "regs.h"

#include <string.h>

_Static_assert(sizeof(PdirectShHeader) == 64, "header layout");
_Static_assert(sizeof(PdirectShSection) == 16, "section layout");
_Static_assert(sizeof(PdirectShProgram) == 32, "program layout");
_Static_assert(sizeof(PdirectShReg) == 16, "register layout");
_Static_assert(sizeof(PdirectShUserSgpr) == 8, "user SGPR layout");
_Static_assert(sizeof(PdirectShResource) == 16, "resource layout");
_Static_assert(sizeof(PdirectShVarying) == 8, "varying layout");
_Static_assert(sizeof(PdirectShVertexInput) == 4, "vertex input layout");

#define CRC_AT offsetof(PdirectShHeader, crc32)

uint32_t pdirect_sh_crc(const void *data, size_t size) { // CRC-32 (IEEE 802.3), a nibble at a time: 64 bytes of table
    static const uint32_t T[16] = {
        0x00000000, 0x1db71064, 0x3b6e20c8, 0x26d930ac, 0x76dc4190, 0x6b6b51f4, 0x4db26158, 0x5005713c,
        0xedb88320, 0xf00f9344, 0xd6d6a3e8, 0xcb61b38c, 0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c};
    const uint8_t *p = data;
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < size; i++) {
        c ^= i - CRC_AT < 4 ? 0 : p[i];                  // unsigned wrap: true only for the field's own four bytes
        c = T[c & 15] ^ (c >> 4);
        c = T[c & 15] ^ (c >> 4);
    }
    return ~c;
}

const char *pdirect_sh_result_name(PdirectShResult r) {
    static const char *const N[PDIRECT_SH_RESULT_COUNT_] = {
        "ok", "too small", "bad magic", "bad version", "bad size", "bad crc", "wrong chip", "bad isa flags", "bad stage",
        "bad section", "missing section", "bad program", "bad register", "bad user sgpr", "bad resource", "bad varying",
        "reserved field not zero"};
    return (unsigned)r < PDIRECT_SH_RESULT_COUNT_ ? N[r] : "?";
}

// SH offsets by hardware stage, from Mesa's src/amd/registers/gfx10.json and gfx103.json (the same in both).
static const struct { uint16_t pgm_lo, pgm_hi, user_data; } STAGE[] = {
    [PDIRECT_HW_NGG] = {0x0c8, 0x0c9, 0x08c}, // SPI_SHADER_PGM_LO/HI_ES, SPI_SHADER_USER_DATA_GS_0
    [PDIRECT_HW_PS] = {0x008, 0x009, 0x00c}, // SPI_SHADER_PGM_LO/HI_PS, SPI_SHADER_USER_DATA_PS_0
    [PDIRECT_HW_CS] = {0x20c, 0x20d, 0x240}, // COMPUTE_PGM_LO/HI, COMPUTE_USER_DATA_0
};

// The registers a file may write, by hardware stage. All else belongs to the preamble, the pipeline state or the draw.
#define CX(r) {PDIRECT_REG_CX, CX_##r}
#define SH(r) {PDIRECT_REG_SH, SH_##r}
#define UC(r) {PDIRECT_REG_UC, UC_##r}
static const struct { uint8_t space; uint16_t offset; } MAY_WRITE[][20] = {
    [PDIRECT_HW_NGG] = {
        SH(SPI_SHADER_PGM_LO_ES), SH(SPI_SHADER_PGM_HI_ES), SH(SPI_SHADER_PGM_RSRC1_GS), SH(SPI_SHADER_PGM_RSRC2_GS),
        CX(SPI_VS_OUT_CONFIG), CX(SPI_SHADER_IDX_FORMAT), CX(SPI_SHADER_POS_FORMAT), CX(PA_CL_VS_OUT_CNTL),
        CX(VGT_PRIMITIVEID_EN), CX(VGT_ESGS_RING_ITEMSIZE), CX(GE_MAX_OUTPUT_PER_SUBGROUP), CX(GE_NGG_SUBGRP_CNTL),
        CX(VGT_GS_MAX_VERT_OUT), CX(VGT_GS_ONCHIP_CNTL), CX(VGT_GS_INSTANCE_CNT), CX(VGT_SHADER_STAGES_EN),
        UC(GE_CNTL), UC(GE_PC_ALLOC)},
    [PDIRECT_HW_PS] = {
        SH(SPI_SHADER_PGM_LO_PS), SH(SPI_SHADER_PGM_HI_PS), SH(SPI_SHADER_PGM_RSRC1_PS), SH(SPI_SHADER_PGM_RSRC2_PS),
        CX(SPI_PS_INPUT_ENA), CX(SPI_PS_INPUT_ADDR), CX(SPI_PS_IN_CONTROL), CX(SPI_BARYC_CNTL), CX(SPI_SHADER_Z_FORMAT),
        CX(SPI_SHADER_COL_FORMAT), CX(CB_SHADER_MASK), CX(DB_SHADER_CONTROL), CX(PA_SC_SHADER_CONTROL)},
    [PDIRECT_HW_CS] = {
        SH(COMPUTE_PGM_LO), SH(COMPUTE_PGM_HI), SH(COMPUTE_PGM_RSRC1), SH(COMPUTE_PGM_RSRC2), SH(COMPUTE_PGM_RSRC3),
        SH(COMPUTE_NUM_THREAD_X), SH(COMPUTE_NUM_THREAD_Y), SH(COMPUTE_NUM_THREAD_Z), SH(COMPUTE_RESOURCE_LIMITS)},
};
#undef CX
#undef SH
#undef UC

static int may_write(uint32_t stage, uint32_t space, uint32_t offset) {
    for (uint32_t i = 0; i < sizeof MAY_WRITE[0] / sizeof MAY_WRITE[0][0] && MAY_WRITE[stage][i].space; i++)
        if (MAY_WRITE[stage][i].space == space && MAY_WRITE[stage][i].offset == offset) return 1;
    return 0;
}

static PdirectShResult check_program(const PdirectShHeader *h, const PdirectShProgram *p, uint32_t code_bytes) {
    if (!p->code_size || p->code_size & 3 || p->code_size > code_bytes || p->const_size != code_bytes - p->code_size)
        return PDIRECT_SH_BAD_PROGRAM;
    // GFX10: 108 SGPRs (VCC is s106-s107 and gets allocated too), 256 VGPRs, 64 KiB of LDS. Compute has 16 user SGPRs.
    if (p->sgprs > 108 || p->vgprs > 256 || p->lds_bytes > 65536) return PDIRECT_SH_BAD_PROGRAM;
    if (p->user_sgpr_count > (h->hw_stage == PDIRECT_HW_CS ? 16 : 32) || p->user_data_reg != STAGE[h->hw_stage].user_data)
        return PDIRECT_SH_BAD_PROGRAM;
    int groups = p->workgroup[0] && p->workgroup[1] && p->workgroup[2];
    int any = p->workgroup[0] || p->workgroup[1] || p->workgroup[2];
    int wants = h->hw_stage == PDIRECT_HW_CS || h->api_stage == PDIRECT_API_MESH;
    // At most 1,024 threads in a group (Mesa's limit for the chip). 64 bits hold any product of three 16-bit sizes.
    if ((uint64_t)p->workgroup[0] * p->workgroup[1] * p->workgroup[2] > 1024) return PDIRECT_SH_BAD_PROGRAM;
    if (p->payload_bytes && h->api_stage != PDIRECT_API_TASK && h->api_stage != PDIRECT_API_MESH) return PDIRECT_SH_BAD_PROGRAM;
    return (wants ? groups : !any) ? PDIRECT_SH_OK : PDIRECT_SH_BAD_PROGRAM;
}

static PdirectShResult check_regs(const PdirectShader *s) {
    int lo = 0, hi = 0;
    for (uint32_t i = 0; i < s->reg_count; i++) {
        const PdirectShReg *r = &s->regs[i];
        if (r->reserved) return PDIRECT_SH_BAD_RESERVED;
        if (!may_write(s->header.hw_stage, r->space, r->offset)) return PDIRECT_SH_BAD_REG;
        if (r->kind < PDIRECT_REGK_LITERAL || r->kind > PDIRECT_REGK_CODE_HI) return PDIRECT_SH_BAD_REG;
        if (r->kind == PDIRECT_REGK_CODE_LO || r->kind == PDIRECT_REGK_CODE_HI) {
            int is_lo = r->kind == PDIRECT_REGK_CODE_LO;
            if (r->space != PDIRECT_REG_SH || r->value & r->mask ||
                r->offset != (is_lo ? STAGE[s->header.hw_stage].pgm_lo : STAGE[s->header.hw_stage].pgm_hi) ||
                r->mask != (is_lo ? 0xffffffffu : 0xffu))
                return PDIRECT_SH_BAD_REG;
            *(r->kind == PDIRECT_REGK_CODE_LO ? &lo : &hi) += 1;
        }
        for (uint32_t j = 0; j < i; j++)                          // the second write would silently win
            if (s->regs[j].space == r->space && s->regs[j].offset == r->offset) return PDIRECT_SH_BAD_REG;
    }
    return lo == 1 && hi == 1 ? PDIRECT_SH_OK : PDIRECT_SH_BAD_REG;
}

static PdirectShResult check_user_sgprs(const PdirectShader *s, uint32_t *kinds) {
    uint64_t used = 0;
    for (uint32_t i = 0; i < s->user_sgpr_count; i++) {
        const PdirectShUserSgpr *u = &s->user_sgprs[i];
        if (u->reserved) return PDIRECT_SH_BAD_RESERVED;
        if (!u->kind || u->kind >= PDIRECT_US_COUNT_ || !u->count || u->first + u->count > s->program.user_sgpr_count)
            return PDIRECT_SH_BAD_USER_SGPR;
        const uint32_t want = u->kind == PDIRECT_US_GROUP_COUNT ? 3 : u->kind == PDIRECT_US_SCRATCH_PTR || u->kind == PDIRECT_US_TASK_RINGS ? 2 :
                              u->kind == PDIRECT_US_NGG_CULL && u->index ? 4 : 1;
        if (u->kind != PDIRECT_US_PUSH_INLINE && u->count != want) return PDIRECT_SH_BAD_USER_SGPR;
        if (u->index && u->kind != PDIRECT_US_PUSH_INLINE && (u->kind != PDIRECT_US_NGG_CULL || u->index > 1)) return PDIRECT_SH_BAD_USER_SGPR;
        uint64_t bits = ((1ull << u->count) - 1) << u->first;
        if (used & bits) return PDIRECT_SH_BAD_USER_SGPR;         // two meanings for one register
        used |= bits;
        *kinds |= 1u << u->kind;
    }
    return PDIRECT_SH_OK;
}

static PdirectShResult check_resources(const PdirectShader *s, uint32_t kinds) {
    for (uint32_t i = 0; i < s->resource_count; i++) {
        const PdirectShResource *r = &s->resources[i];
        if (r->reserved) return PDIRECT_SH_BAD_RESERVED;
        if (!r->kind || r->kind >= PDIRECT_RES_COUNT_ || !r->count || r->flags & ~PDIRECT_RESF_WRITTEN || r->offset & 3)
            return PDIRECT_SH_BAD_RESOURCE;
        // A resource whose table or heap pointer no user SGPR carries would read address 0 on the GPU.
        int tex = r->kind == PDIRECT_RES_TEXTURE || r->kind == PDIRECT_RES_TEXTURE_SAMPLER || r->kind == PDIRECT_RES_IMAGE ||
                  r->kind == PDIRECT_RES_TEXEL_BUFFER || r->kind == PDIRECT_RES_IMAGE_BUFFER;
        int samp = r->kind == PDIRECT_RES_SAMPLER || r->kind == PDIRECT_RES_TEXTURE_SAMPLER;
        uint32_t need;
        switch (r->mode) {
        case PDIRECT_BIND_CONST_TABLE: need = r->kind == PDIRECT_RES_UBO ? 1u << PDIRECT_US_TABLE_CONST : 0; break;
        case PDIRECT_BIND_RES_TABLE: need = 1u << PDIRECT_US_TABLE_RES; break;
        case PDIRECT_BIND_HEAP: need = 1u << PDIRECT_US_TABLE_CONST | (tex ? 1u << PDIRECT_US_HEAP_TEX : 0) | (samp ? 1u << PDIRECT_US_HEAP_SAMP : 0); break;
        default: need = 0;
        }
        if (!need || (kinds & need) != need || (r->mode == PDIRECT_BIND_HEAP ? r->handle_slot >= 32 : r->handle_slot)) return PDIRECT_SH_BAD_RESOURCE;
    }
    return PDIRECT_SH_OK;
}

static PdirectShResult check_varyings(const PdirectShader *s) {
    if (s->varying_count && s->header.hw_stage == PDIRECT_HW_CS) return PDIRECT_SH_BAD_VARYING;
    if (s->vertex_input_count && s->header.api_stage != PDIRECT_API_VS) return PDIRECT_SH_BAD_VARYING;
    uint32_t slots = 0, inputs = 0;
    for (uint32_t i = 0; i < s->varying_count; i++) {
        const PdirectShVarying *v = &s->varyings[i];
        if (v->slot >= 32 || slots >> v->slot & 1 || !v->components || v->components > 15 || v->flags & ~PDIRECT_VARF_ALL ||
            v->default_bits > 3 || v->location >= PDIRECT_VAR_COUNT_)
            return PDIRECT_SH_BAD_VARYING;
        for (uint32_t j = 0; j < i; j++)
            if (s->varyings[j].location == v->location) return PDIRECT_SH_BAD_VARYING; // linking would be ambiguous
        slots |= 1u << v->slot;
    }
    for (uint32_t i = 0; i < s->vertex_input_count; i++) {
        const PdirectShVertexInput *v = &s->vertex_inputs[i];
        if (v->reserved) return PDIRECT_SH_BAD_RESERVED;
        if (v->location >= 32 || inputs >> v->location & 1 || !v->components || v->components > 15 || v->base_type > 2)
            return PDIRECT_SH_BAD_VARYING;
        inputs |= 1u << v->location;
    }
    return PDIRECT_SH_OK;
}

PdirectShResult pdirect_sh_open(const void *data, size_t size, PdirectShader *out) {
    static const uint32_t ELEM[PDIRECT_SEC_COUNT_] = {
        [PDIRECT_SEC_CODE] = 4, [PDIRECT_SEC_PROGRAM] = sizeof(PdirectShProgram), [PDIRECT_SEC_REGS] = sizeof(PdirectShReg),
        [PDIRECT_SEC_USER_SGPRS] = sizeof(PdirectShUserSgpr), [PDIRECT_SEC_RESOURCES] = sizeof(PdirectShResource),
        [PDIRECT_SEC_VARYINGS] = sizeof(PdirectShVarying), [PDIRECT_SEC_VERTEX_INPUTS] = sizeof(PdirectShVertexInput),
        [PDIRECT_SEC_COMPILER] = 1};
    const uint8_t *base = data;
    PdirectShader s = {0};
    if (!data || (uintptr_t)data & 3 || size < sizeof s.header) return PDIRECT_SH_TOO_SMALL;
    memcpy(&s.header, base, sizeof s.header);
    const PdirectShHeader *h = &s.header;
    if (h->magic != PDIRECT_SH_MAGIC) return PDIRECT_SH_BAD_MAGIC;
    if (h->major != PDIRECT_SH_MAJOR || h->minor != PDIRECT_SH_MINOR) return PDIRECT_SH_BAD_VERSION;
    if (h->file_size != size) return PDIRECT_SH_BAD_SIZE;
    if (h->crc32 != pdirect_sh_crc(data, size)) return PDIRECT_SH_BAD_CRC;
    if (h->chip != PDIRECT_SH_CHIP_GFX1013) return PDIRECT_SH_BAD_CHIP;
    if (h->isa_flags & ~(uint32_t)PDIRECT_ISA_ALL) return PDIRECT_SH_BAD_ISA;
    if (h->reserved0 || h->reserved1) return PDIRECT_SH_BAD_RESERVED;
    static const uint8_t HW[] = {0, PDIRECT_HW_NGG, PDIRECT_HW_PS, PDIRECT_HW_CS, PDIRECT_HW_CS, PDIRECT_HW_NGG}; // by API stage
    if (h->api_stage < PDIRECT_API_VS || h->api_stage > PDIRECT_API_MESH || h->hw_stage != HW[h->api_stage] ||
        (h->wave_size != 32 && h->wave_size != 64))
        return PDIRECT_SH_BAD_STAGE;
    if (!h->section_count || h->section_count > PDIRECT_SH_MAX_SECTIONS ||
        (size - sizeof *h) / sizeof(PdirectShSection) < h->section_count)
        return PDIRECT_SH_BAD_SECTION;

    size_t body = sizeof *h + h->section_count * sizeof(PdirectShSection);
    PdirectShSection by_type[PDIRECT_SEC_COUNT_] = {0};
    for (uint32_t i = 0; i < h->section_count; i++) {
        PdirectShSection e;
        memcpy(&e, base + sizeof *h + i * sizeof e, sizeof e);
        if (e.reserved) return PDIRECT_SH_BAD_RESERVED;
        if (!e.type || e.type >= PDIRECT_SEC_COUNT_ || by_type[e.type].type) return PDIRECT_SH_BAD_SECTION;
        if (!e.size || e.size % ELEM[e.type] || e.offset & (e.type == PDIRECT_SEC_CODE ? PDIRECT_SH_CODE_ALIGN - 1 : 3) ||
            e.offset < body || e.offset > size || e.size > size - e.offset)
            return PDIRECT_SH_BAD_SECTION;
        for (int t = 1; t < PDIRECT_SEC_COUNT_; t++)
            if (by_type[t].type && e.offset < by_type[t].offset + by_type[t].size && by_type[t].offset < e.offset + e.size)
                return PDIRECT_SH_BAD_SECTION;                    // overlap; no wrap, both ends are inside the file
        by_type[e.type] = e;
    }
    if (!by_type[PDIRECT_SEC_CODE].type || !by_type[PDIRECT_SEC_REGS].type || !by_type[PDIRECT_SEC_PROGRAM].type)
        return PDIRECT_SH_MISSING_SECTION;
    if (by_type[PDIRECT_SEC_PROGRAM].size != sizeof s.program) return PDIRECT_SH_BAD_SECTION;
    memcpy(&s.program, base + by_type[PDIRECT_SEC_PROGRAM].offset, sizeof s.program);
    s.code = base + by_type[PDIRECT_SEC_CODE].offset;
#define TABLE(type_, ptr, n) \
    if (by_type[type_].type) s.ptr = (const void *)(base + by_type[type_].offset), s.n = by_type[type_].size / ELEM[type_]
    TABLE(PDIRECT_SEC_REGS, regs, reg_count);
    TABLE(PDIRECT_SEC_USER_SGPRS, user_sgprs, user_sgpr_count);
    TABLE(PDIRECT_SEC_RESOURCES, resources, resource_count);
    TABLE(PDIRECT_SEC_VARYINGS, varyings, varying_count);
    TABLE(PDIRECT_SEC_VERTEX_INPUTS, vertex_inputs, vertex_input_count);
#undef TABLE
    if (s.reg_count > 256 || s.resource_count > 1024) return PDIRECT_SH_BAD_SECTION; // bounds the quadratic check above

    uint32_t kinds = 0;
    PdirectShResult r = check_program(h, &s.program, by_type[PDIRECT_SEC_CODE].size);
    if (!r) r = check_regs(&s);
    if (!r) r = check_user_sgprs(&s, &kinds);
    if (!r) r = check_resources(&s, kinds);
    if (!r) r = check_varyings(&s);
    if (!r) *out = s;
    return r;
}
