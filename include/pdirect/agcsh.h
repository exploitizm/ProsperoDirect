// .agcsh: one compiled shader stage for the PS5 GPU (gfx1013), independent of the compiler that made it.
//
// The runtime copies the code, writes the registers, fills the user SGPRs by meaning and links varyings by location. It
// never reads ISA and never asks which compiler ran. docs/architecture.md section 5 has the reasons; this header is the
// format. Status: DRAFT 0.x until M3 freezes 1.0; a 0.x reader accepts only its own minor version.
//
// Little-endian, every offset from the start of the file, sections 4-byte aligned (code 256). Structs have no padding.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PDIRECT_SH_MAGIC 0x48534741u // "AGSH"
#define PDIRECT_SH_MAJOR 1
#define PDIRECT_SH_MINOR 0
#define PDIRECT_SH_CHIP_GFX1013 1013u
#define PDIRECT_SH_CODE_ALIGN 256u
#define PDIRECT_SH_MAX_SECTIONS 16u

typedef enum { PDIRECT_API_VS = 1, PDIRECT_API_FS, PDIRECT_API_CS, PDIRECT_API_TASK, PDIRECT_API_MESH } PdirectApiStage;
// The hardware stage it runs as. There is no legacy VS or GS: legacy GS hangs this GPU, and NGG covers both.
typedef enum { PDIRECT_HW_NGG = 1, PDIRECT_HW_PS, PDIRECT_HW_CS } PdirectHwStage;

// How the code was generated. The runtime refuses a profile it was not told is safe on this console.
enum {
    PDIRECT_ISA_GFX10_3_CODEGEN = 1u << 0,  // ACO's GFX10.3 instruction selection
    PDIRECT_ISA_HAZARDS_GFX10_1 = 1u << 1,  // the GFX10.1 hazard work-arounds are in
    PDIRECT_ISA_NO_DOT = 1u << 2,           // no accelerated dot product (this GPU does not compute them)
    PDIRECT_ISA_SCRATCH_MUBUF = 1u << 3,    // scratch through buffer instructions (FLAT_SCRATCH faults)
    PDIRECT_ISA_ALL = (1u << 4) - 1,
};

typedef struct {
    uint32_t magic;
    uint16_t major, minor;
    uint32_t file_size;
    uint32_t crc32;                         // of the whole file with this field as 0
    uint32_t chip;                          // PDIRECT_SH_CHIP_*
    uint32_t isa_flags;                     // PDIRECT_ISA_*
    uint32_t address32_hi;                  // high half of every 32-bit pointer the code builds
    uint8_t api_stage, hw_stage;
    uint8_t wave_size;                      // 32 or 64
    uint8_t reserved0;
    uint64_t source_hash[2];                // of the SPIR-V
    uint64_t options_hash;                  // of everything else that changed the output (state key, specialization)
    uint32_t section_count;                 // PdirectShSection[] follows the header
    uint32_t reserved1;
} PdirectShHeader;

typedef enum {
    PDIRECT_SEC_CODE = 1,                   // ISA, then its constant data
    PDIRECT_SEC_PROGRAM,                    // one PdirectShProgram
    PDIRECT_SEC_REGS,                       // PdirectShReg[]
    PDIRECT_SEC_USER_SGPRS,                 // PdirectShUserSgpr[]
    PDIRECT_SEC_RESOURCES,                  // PdirectShResource[]
    PDIRECT_SEC_VARYINGS,                   // PdirectShVarying[]: outputs of NGG, inputs of PS
    PDIRECT_SEC_VERTEX_INPUTS,              // PdirectShVertexInput[]
    PDIRECT_SEC_COMPILER,                   // text: compiler and commit, for reports only
    PDIRECT_SEC_COUNT_,
} PdirectShSectionType;

typedef struct { uint32_t type, offset, size, reserved; } PdirectShSection;

typedef struct {
    uint32_t code_size;                     // ISA bytes with prefetch padding; constant data starts here
    uint32_t const_size;                    // bytes of constant data after it, padded to 4 (reached PC-relative)
    uint16_t sgprs, vgprs;
    uint16_t user_sgpr_count;
    uint16_t user_data_reg;                 // SH offset of USER_DATA_0. User SGPR n is register user_data_reg + n,
                                            // whatever ISA register it arrives in (s8 + n in a merged NGG shader)
    uint32_t lds_bytes;
    uint32_t scratch_bytes_per_wave;
    uint16_t workgroup[3];                  // compute, task and mesh; 0 otherwise
    uint16_t payload_bytes;                 // task and mesh: the payload they share
} PdirectShProgram;

typedef enum { PDIRECT_REG_CX = 1, PDIRECT_REG_SH, PDIRECT_REG_UC } PdirectRegSpace;
typedef enum {
    PDIRECT_REGK_LITERAL = 1,               // write value
    PDIRECT_REGK_CODE_LO,                   // (code address >> 8), low 32 bits
    PDIRECT_REGK_CODE_HI,                   // (code address >> 40) in the low bits `mask` selects, or'ed with value
} PdirectRegKind;
// A file may write only the registers of its hardware stage that pdirect_sh_open lists; everything else is the runtime's.
typedef struct {
    uint8_t space, kind;
    uint16_t reserved;
    uint32_t offset;                        // dwords from the start of the space, as SET_*_REG takes it
    uint32_t value, mask;
} PdirectShReg;

// What a user SGPR holds. Table pointers are 32-bit (address32_hi completes them).
typedef enum {
    PDIRECT_US_TABLE_CONST = 1,             // V# of the uniform buffers: changes on nearly every draw
    PDIRECT_US_TABLE_RES,                   // T#, S#, V# of everything else: changes rarely
    PDIRECT_US_HEAP_TEX,                    // the global T# heap (resources with PDIRECT_BIND_HEAP)
    PDIRECT_US_HEAP_SAMP,                   // the global S# heap
    PDIRECT_US_TABLE_VERTEX,                // one V# per vertex input at 16 * location: format, swizzle, offset included
    PDIRECT_US_PUSH_INLINE,                 // push-constant dwords; index = first dword
    PDIRECT_US_PUSH_PTR,
    PDIRECT_US_BASE_VERTEX,
    PDIRECT_US_START_INSTANCE,
    PDIRECT_US_DRAW_ID,
    PDIRECT_US_GROUP_COUNT,                 // 3 dwords
    PDIRECT_US_NGG_LDS_LAYOUT,
    PDIRECT_US_NGG_CULL,                    // index 0: settings; index 1: viewport scale and offset, 4 dwords
    PDIRECT_US_SCRATCH_PTR,                 // 2 dwords. Compute and task: dwords 0-1 of the scratch V# (address, bit 31 of
                                            // dword 1 = swizzle). Pixel: the address of those two dwords. NGG: the
                                            // same address, but in SPI_SHADER_USER_DATA_ADDR_LO/HI_GS and not listed
    PDIRECT_US_TASK_RINGS,                  // 2 dwords: the address of the ring descriptors task shaders write through
    PDIRECT_US_TASK_RING_ENTRY,             // task and mesh: this draw's first ring entry
    PDIRECT_US_COUNT_,
} PdirectUserSgprKind;
typedef struct { uint16_t kind, index; uint8_t first, count; uint16_t reserved; } PdirectShUserSgpr;

typedef enum { PDIRECT_RES_UBO = 1, PDIRECT_RES_SSBO, PDIRECT_RES_TEXTURE, PDIRECT_RES_SAMPLER, PDIRECT_RES_TEXTURE_SAMPLER,
               PDIRECT_RES_IMAGE, PDIRECT_RES_TEXEL_BUFFER, PDIRECT_RES_IMAGE_BUFFER, PDIRECT_RES_COUNT_ } PdirectResKind;
typedef enum {
    PDIRECT_BIND_CONST_TABLE = 1,           // at `offset` bytes in PDIRECT_US_TABLE_CONST
    PDIRECT_BIND_RES_TABLE,                 // at `offset` bytes in PDIRECT_US_TABLE_RES
    PDIRECT_BIND_HEAP,                      // the shader reads a handle itself: the word at byte `offset` of the buffer in
                                            // entry `handle_slot` of the constant table. Bits 0-19: T#, bits 20-31: S#
} PdirectBindMode;
typedef struct {
    uint16_t binding;                       // the SPIR-V's, with set
    uint8_t kind, mode;
    uint16_t count;                         // array length
    uint16_t handle_slot;                   // PDIRECT_BIND_HEAP only
    uint32_t offset;
    uint8_t set, reserved;
    uint16_t flags;                         // PDIRECT_RESF_*
} PdirectShResource;
enum { PDIRECT_RESF_WRITTEN = 1u << 0 };

// `location` below PDIRECT_VAR_BUILTIN is the SPIR-V's; from there on it names a built-in that also travels as a parameter.
typedef enum { PDIRECT_VAR_BUILTIN = 64, PDIRECT_VAR_PRIMITIVE_ID = PDIRECT_VAR_BUILTIN, PDIRECT_VAR_LAYER, PDIRECT_VAR_VIEWPORT,
               PDIRECT_VAR_CLIP_DIST0, PDIRECT_VAR_CLIP_DIST1, PDIRECT_VAR_POINT_COORD, PDIRECT_VAR_COUNT_ } PdirectVarLocation;
typedef struct {
    uint8_t location, slot;                 // slot: parameter-export index (NGG) or input index (PS)
    uint8_t components;                     // mask
    uint8_t flags;                          // PDIRECT_VARF_*
    uint32_t default_bits;                  // PS: 0 = (0,0,0,0), 1 = (0,0,0,1), 2 = (1,1,1,0), 3 = (1,1,1,1) if unwritten
} PdirectShVarying;
enum {
    PDIRECT_VARF_FLAT = 1u << 0,
    PDIRECT_VARF_FP16 = 1u << 1,
    PDIRECT_VARF_PER_PRIMITIVE = 1u << 2,   // reported to read 0 on this GPU: the runtime refuses it until a probe passes
    PDIRECT_VARF_ALL = (1u << 3) - 1,
};

typedef struct { uint8_t location, components, base_type, reserved; } PdirectShVertexInput; // base_type: 0 float 1 sint 2 uint

typedef enum {
    PDIRECT_SH_OK, PDIRECT_SH_TOO_SMALL, PDIRECT_SH_BAD_MAGIC, PDIRECT_SH_BAD_VERSION, PDIRECT_SH_BAD_SIZE, PDIRECT_SH_BAD_CRC,
    PDIRECT_SH_BAD_CHIP, PDIRECT_SH_BAD_ISA, PDIRECT_SH_BAD_STAGE, PDIRECT_SH_BAD_SECTION, PDIRECT_SH_MISSING_SECTION,
    PDIRECT_SH_BAD_PROGRAM, PDIRECT_SH_BAD_REG, PDIRECT_SH_BAD_USER_SGPR, PDIRECT_SH_BAD_RESOURCE, PDIRECT_SH_BAD_VARYING,
    PDIRECT_SH_BAD_RESERVED, PDIRECT_SH_RESULT_COUNT_,
} PdirectShResult;

// Pointers into the caller's file, set only by a successful pdirect_sh_open. Tables may be unused: count 0.
typedef struct {
    PdirectShHeader header;
    PdirectShProgram program;
    const uint8_t *code;                    // code_size + const_size bytes
    const PdirectShReg *regs;
    const PdirectShUserSgpr *user_sgprs;
    const PdirectShResource *resources;
    const PdirectShVarying *varyings;
    const PdirectShVertexInput *vertex_inputs;
    uint32_t reg_count, user_sgpr_count, resource_count, varying_count, vertex_input_count;
} PdirectShader;

// Checks everything the runtime later relies on, so a damaged or foreign file is refused here and not by a GPU hang.
// data must be 4-byte aligned. No allocation; safe on any bytes.
PdirectShResult pdirect_sh_open(const void *data, size_t size, PdirectShader *out);
uint32_t pdirect_sh_crc(const void *data, size_t size); // of a file image, its crc32 field counted as 0
const char *pdirect_sh_result_name(PdirectShResult r);

#ifdef __cplusplus
}
#endif
