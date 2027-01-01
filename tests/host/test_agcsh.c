// The .agcsh reader: a valid file opens, each broken rule gives its own error, and random damage never reads outside the
// file (run under ASan and UBSan). The blob is synthetic: four words that stand for code.
#include "pdirect/agcsh.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    PdirectShHeader h;
    PdirectShSection s[7];
    PdirectShProgram prog;
    PdirectShReg reg[4];
    PdirectShUserSgpr us[3];
    PdirectShResource res[2];
    PdirectShVarying var[2];
    PdirectShVertexInput vin[2];
    uint8_t pad[512 - 64 - 7 * 16 - 32 - 64 - 24 - 32 - 16 - 8];
    uint32_t code[8];
} Blob;
_Static_assert(offsetof(Blob, code) == 512, "code alignment");

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); puts(""); } } while (0)

static void seal(Blob *b) { b->h.crc32 = pdirect_sh_crc(b, sizeof *b); }
static Blob valid(void) {
    Blob b;
    memset(&b, 0, sizeof b);
    b.h = (PdirectShHeader){.magic = PDIRECT_SH_MAGIC, .major = PDIRECT_SH_MAJOR, .minor = PDIRECT_SH_MINOR, .file_size = sizeof b,
                            .chip = PDIRECT_SH_CHIP_GFX1013, .isa_flags = PDIRECT_ISA_ALL, .address32_hi = 2, .api_stage = PDIRECT_API_VS,
                            .hw_stage = PDIRECT_HW_NGG, .wave_size = 64, .section_count = 7};
#define S(i, t, f) b.s[i] = (PdirectShSection){t, offsetof(Blob, f), sizeof b.f, 0}
    S(0, PDIRECT_SEC_CODE, code); S(1, PDIRECT_SEC_PROGRAM, prog); S(2, PDIRECT_SEC_REGS, reg); S(3, PDIRECT_SEC_USER_SGPRS, us);
    S(4, PDIRECT_SEC_RESOURCES, res); S(5, PDIRECT_SEC_VARYINGS, var); S(6, PDIRECT_SEC_VERTEX_INPUTS, vin);
    b.prog = (PdirectShProgram){.code_size = 16, .const_size = 16, .sgprs = 16, .vgprs = 8, .user_sgpr_count = 6, .user_data_reg = 0x8c};
    b.reg[0] = (PdirectShReg){PDIRECT_REG_SH, PDIRECT_REGK_CODE_LO, 0, 0xc8, 0, 0xffffffff};
    b.reg[1] = (PdirectShReg){PDIRECT_REG_SH, PDIRECT_REGK_CODE_HI, 0, 0xc9, 0, 0xff};
    b.reg[2] = (PdirectShReg){PDIRECT_REG_CX, PDIRECT_REGK_LITERAL, 0, 0x1b1, 2, 0xffffffff};
    b.reg[3] = (PdirectShReg){PDIRECT_REG_CX, PDIRECT_REGK_LITERAL, 0, 0x207, 1, 0xffffffff};
    b.us[0] = (PdirectShUserSgpr){PDIRECT_US_TABLE_CONST, 0, 0, 1, 0};
    b.us[1] = (PdirectShUserSgpr){PDIRECT_US_HEAP_TEX, 0, 1, 1, 0};
    b.us[2] = (PdirectShUserSgpr){PDIRECT_US_PUSH_INLINE, 0, 2, 4, 0};
    b.res[0] = (PdirectShResource){1, PDIRECT_RES_UBO, PDIRECT_BIND_CONST_TABLE, 1, 0, 0, 0, 0, 0};
    b.res[1] = (PdirectShResource){2, PDIRECT_RES_TEXTURE, PDIRECT_BIND_HEAP, 1, 2, 32, 0, 0, 0};
    b.var[0] = (PdirectShVarying){0, 0, 15, 0, 0};
    b.var[1] = (PdirectShVarying){1, 1, 3, PDIRECT_VARF_FLAT, 1};
    b.vin[0] = (PdirectShVertexInput){0, 7, 0, 0};
    b.vin[1] = (PdirectShVertexInput){3, 15, 2, 0};
    seal(&b);
    return b;
}

int main(void) {
    PdirectShader sh;
    Blob b = valid();
    CHECK(pdirect_sh_crc("123456789\0\0\0\0\0\0", 9) == 0xcbf43926u, "CRC-32 check value"); // 9 bytes end before the field
    PdirectShResult r = pdirect_sh_open(&b, sizeof b, &sh);
    CHECK(r == PDIRECT_SH_OK, "valid file: %s", pdirect_sh_result_name(r));
    CHECK(sh.reg_count == 4 && sh.user_sgpr_count == 3 && sh.resource_count == 2 && sh.varying_count == 2 &&
          sh.vertex_input_count == 2 && sh.code == (const uint8_t *)b.code && sh.program.user_data_reg == 0x8c, "views");

    int cases = 0;
#define BAD(want, ...) do { b = valid(); __VA_ARGS__; seal(&b); memset(&sh, 0x5a, sizeof sh); PdirectShader was = sh; \
        r = pdirect_sh_open(&b, sizeof b, &sh); cases++; \
        CHECK(r == want, "%s: want %s, got %s", #__VA_ARGS__, pdirect_sh_result_name(want), pdirect_sh_result_name(r)); \
        CHECK(!memcmp(&was, &sh, sizeof sh), "%s: out written on failure", #__VA_ARGS__); } while (0)
    BAD(PDIRECT_SH_BAD_MAGIC, b.h.magic ^= 1);
    BAD(PDIRECT_SH_BAD_VERSION, b.h.minor++);
    BAD(PDIRECT_SH_BAD_SIZE, b.h.file_size--);
    BAD(PDIRECT_SH_BAD_CHIP, b.h.chip = 1030);
    BAD(PDIRECT_SH_BAD_ISA, b.h.isa_flags |= 1u << 30);
    BAD(PDIRECT_SH_BAD_RESERVED, b.h.reserved1 = 1);
    BAD(PDIRECT_SH_BAD_STAGE, b.h.hw_stage = PDIRECT_HW_PS);
    BAD(PDIRECT_SH_BAD_STAGE, b.h.api_stage = 9);
    BAD(PDIRECT_SH_BAD_STAGE, b.h.wave_size = 16);
    BAD(PDIRECT_SH_BAD_SECTION, b.h.section_count = 0);
    BAD(PDIRECT_SH_BAD_SECTION, b.h.section_count = 0xffffffff);
    BAD(PDIRECT_SH_BAD_SECTION, b.s[0].offset += 4);                    // code not 256-aligned
    BAD(PDIRECT_SH_BAD_SECTION, b.s[0].size = 0xfffffffc);              // offset + size wraps
    BAD(PDIRECT_SH_BAD_SECTION, b.s[2].offset = 0xfffffff0);
    BAD(PDIRECT_SH_BAD_SECTION, b.s[2].offset = 0);                     // over the header
    BAD(PDIRECT_SH_BAD_SECTION, b.s[2].size -= 4);                      // not whole entries
    BAD(PDIRECT_SH_BAD_SECTION, b.s[3].type = PDIRECT_SEC_REGS);        // twice
    BAD(PDIRECT_SH_BAD_SECTION, b.s[3].type = 77);
    BAD(PDIRECT_SH_BAD_SECTION, b.s[2].offset = b.s[0].offset; b.s[2].size = 16); // registers inside the code
    BAD(PDIRECT_SH_MISSING_SECTION, b.s[0].type = PDIRECT_SEC_COMPILER);
    BAD(PDIRECT_SH_BAD_PROGRAM, b.prog.code_size = 64);
    BAD(PDIRECT_SH_BAD_PROGRAM, b.prog.const_size = 0);
    BAD(PDIRECT_SH_BAD_PROGRAM, b.prog.sgprs = 109);
    BAD(PDIRECT_SH_BAD_PROGRAM, b.prog.workgroup[0] = 8);               // a vertex shader has none
    BAD(PDIRECT_SH_BAD_PROGRAM, b.prog.user_data_reg = 0xc);            // the pixel stage's
    BAD(PDIRECT_SH_BAD_PROGRAM, b.prog.payload_bytes = 4);              // a vertex shader has no payload
    BAD(PDIRECT_SH_BAD_REG, b.reg[0].offset = 0x8);                     // the pixel stage's code address
    BAD(PDIRECT_SH_BAD_REG, b.reg[1].mask = 0);                         // high address bits would be lost
    BAD(PDIRECT_SH_BAD_REG, b.reg[2].space = 0);
    BAD(PDIRECT_SH_BAD_REG, b.reg[2].offset = 0x400);
    BAD(PDIRECT_SH_BAD_REG, b.reg[2].kind = 0);
    BAD(PDIRECT_SH_BAD_REG, b.reg[2].offset = 0x203);                   // DB_SHADER_CONTROL is the pixel stage's
    BAD(PDIRECT_SH_BAD_REG, b.reg[2].offset = 0x200);                   // DB_DEPTH_CONTROL is pipeline state
    BAD(PDIRECT_SH_BAD_REG, b.reg[2].space = PDIRECT_REG_UC; b.reg[2].offset = 0x242);
    BAD(PDIRECT_SH_BAD_REG, b.reg[3].kind = 4);
    BAD(PDIRECT_SH_BAD_REG, b.reg[3].offset = b.reg[2].offset);         // twice
    BAD(PDIRECT_SH_BAD_REG, b.reg[0].kind = PDIRECT_REGK_LITERAL);      // no code address
    BAD(PDIRECT_SH_BAD_USER_SGPR, b.us[2].first = 1);                   // overlaps
    BAD(PDIRECT_SH_BAD_USER_SGPR, b.us[2].count = 5);                   // past the count
    BAD(PDIRECT_SH_BAD_USER_SGPR, b.us[2].first = 255; b.us[2].count = 255);
    BAD(PDIRECT_SH_BAD_USER_SGPR, b.us[0].count = 0);
    BAD(PDIRECT_SH_BAD_USER_SGPR, b.us[2].kind = PDIRECT_US_GROUP_COUNT); // is always 3 dwords
    BAD(PDIRECT_SH_BAD_RESOURCE, b.us[1].kind = PDIRECT_US_HEAP_SAMP);  // texture heap pointer missing
    BAD(PDIRECT_SH_BAD_RESOURCE, b.res[1].kind = PDIRECT_RES_TEXTURE_SAMPLER);// needs the sampler heap too
    BAD(PDIRECT_SH_BAD_RESOURCE, b.res[1].mode = PDIRECT_BIND_CONST_TABLE); // only UBOs live there
    BAD(PDIRECT_SH_BAD_RESOURCE, b.res[0].count = 0);
    BAD(PDIRECT_SH_BAD_RESOURCE, b.res[1].handle_slot = 32);
    BAD(PDIRECT_SH_BAD_RESOURCE, b.res[0].handle_slot = 1);             // is no handle
    BAD(PDIRECT_SH_BAD_RESERVED, b.res[1].reserved = 1);
    BAD(PDIRECT_SH_BAD_RESOURCE, b.us[0].kind = PDIRECT_US_TABLE_RES; b.s[4].offset += 16; b.s[4].size = 16); // no table to read the handle from
    BAD(PDIRECT_SH_BAD_USER_SGPR, b.us[0].kind = PDIRECT_US_SCRATCH_PTR); // is always 2 dwords
    BAD(PDIRECT_SH_BAD_USER_SGPR, b.us[0].index = 1);
    BAD(PDIRECT_SH_BAD_VARYING, b.var[1].slot = 0);
    BAD(PDIRECT_SH_BAD_VARYING, b.var[1].slot = 200);
    BAD(PDIRECT_SH_BAD_VARYING, b.var[1].location = 0);
    BAD(PDIRECT_SH_BAD_VARYING, b.var[1].location = PDIRECT_VAR_COUNT_);
    BAD(PDIRECT_SH_BAD_VARYING, b.vin[1].location = 0);
    b = valid();
    b.prog.sgprs = 108;                                                 // ACO allocates VCC as s106-s107
    seal(&b);
    CHECK(pdirect_sh_open(&b, sizeof b, &sh) == PDIRECT_SH_OK, "108 SGPRs are legal");
    // A compute shader, with the group sizes at and past the limit.
    b = valid();
    b.h.api_stage = PDIRECT_API_CS, b.h.hw_stage = PDIRECT_HW_CS, b.h.section_count = 5;
    b.prog.user_data_reg = 0x240, b.reg[0].offset = 0x20c, b.reg[1].offset = 0x20d;
    b.reg[2] = (PdirectShReg){PDIRECT_REG_SH, PDIRECT_REGK_LITERAL, 0, 0x212, 0, 0xffffffff};
    b.reg[3] = (PdirectShReg){PDIRECT_REG_SH, PDIRECT_REGK_LITERAL, 0, 0x213, 0, 0xffffffff};
    b.prog.workgroup[0] = 32, b.prog.workgroup[1] = 32, b.prog.workgroup[2] = 1;
    seal(&b);
    r = pdirect_sh_open(&b, sizeof b, &sh);
    CHECK(r == PDIRECT_SH_OK, "compute: %s", pdirect_sh_result_name(r));
    b.prog.workgroup[2] = 2;
    seal(&b);
    CHECK(pdirect_sh_open(&b, sizeof b, &sh) == PDIRECT_SH_BAD_PROGRAM, "2,048 threads");
    b.prog.workgroup[0] = b.prog.workgroup[1] = b.prog.workgroup[2] = 65535;
    seal(&b);
    CHECK(pdirect_sh_open(&b, sizeof b, &sh) == PDIRECT_SH_BAD_PROGRAM, "a product past 32 bits");
    b = valid();
    b.code[0] ^= 1;
    CHECK(pdirect_sh_open(&b, sizeof b, &sh) == PDIRECT_SH_BAD_CRC, "one flipped bit");
    CHECK(pdirect_sh_open(&b, 10, &sh) == PDIRECT_SH_TOO_SMALL && pdirect_sh_open(0, 0, &sh) == PDIRECT_SH_TOO_SMALL, "short input");

    // Random damage, resealed so it gets past the CRC, in a heap block of the exact size so ASan sees any overrun.
    srand(1);
    int opened = 0, seen[PDIRECT_SH_RESULT_COUNT_] = {0};
    for (int i = 0; i < 200000; i++) {
        Blob *h = malloc(sizeof *h);
        *h = valid();
        for (int k = rand() % 4; k >= 0; k--) ((uint8_t *)h)[16 + rand() % (offsetof(Blob, pad) - 16)] = (uint8_t)rand();
        seal(h);
        r = pdirect_sh_open(h, sizeof *h, &sh);
        seen[r]++;
        if (!r) {   // what the runtime would read
            volatile uint32_t sum = 0;
            for (uint32_t j = 0; j < sh.program.code_size + sh.program.const_size; j++) sum += sh.code[j];
            for (uint32_t j = 0; j < sh.reg_count; j++) sum += sh.regs[j].value;
            opened++;
        }
        free(h);
    }
    int kinds = 0;
    for (int i = 0; i < PDIRECT_SH_RESULT_COUNT_; i++) kinds += seen[i] > 0;
    CHECK(kinds >= 10, "the damage reached only %d outcomes", kinds);
    printf("%s: %d rules, 200000 damaged files (%d still valid, %d outcomes)\n", fails ? "FAILED" : "agcsh ok", cases, opened, kinds);
    return fails != 0;
}
