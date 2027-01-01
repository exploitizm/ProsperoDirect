// pdirect-cc internals. MIT, see LICENSE. Built inside a Mesa tree by tools/shaderc/build.py.
#pragma once
#include "nir.h"
#include "radv_shader.h"
#include "radv_shader_args.h"
#include "radv_shader_info.h"
#include "radv_descriptor_set.h"
#include "radv_pipeline_graphics.h"
#include "pdirect/agcsh.h"

// The tables our runtime binds, as descriptor sets RADV already knows how to read.
enum { SET_CONST, SET_RES, SET_HEAP_TEX, SET_HEAP_SAMP, SET_COUNT_ };
enum { MAX_BINDS = 96, CONST_SLOTS = 32 };

typedef struct {
    uint8_t set;
    uint16_t binding;                       // of the SPIR-V
    uint8_t mode;                           // PdirectBindMode
    uint32_t slot, offset;                  // const: slot. res: byte offset, or ~0 to place it. heap: const slot, byte offset
    // filled by the binding pass
    uint8_t kind;                           // PdirectResKind; 0 = the shader does not use it
    uint16_t count, flags;
} Bind;

typedef struct {
    char *in, *out;
    mesa_shader_stage stage;
    Bind bind[MAX_BINDS];
    uint32_t bind_count;
    uint32_t color_format;                  // SPI_SHADER_COL_FORMAT; ~0: 16-bit float or integer after the shader's outputs
    uint32_t instance_rate;                 // vertex attributes that step per instance
    uint32_t topology;                      // 1 points, 2 lines, 3 triangles
    uint32_t wave;                          // 32 or 64
    uint32_t export_prim_id, export_clip, cull, samples, dual_src, task, unwritten_w, compact;
    uint32_t spec_id[32], spec_value[32], spec_count;
    // result
    char error[160];
    uint32_t code_bytes, sgprs, vgprs, scratch, culls, lds, file_bytes;
} Job;

typedef struct { uint8_t mask, base; } VsInput;

bool pdirect_lower_bindings(nir_shader *nir, Job *job, struct radv_descriptor_set_layout *layouts[SET_COUNT_]);
void *pdirect_write(Job *job, const struct radv_compiler_info *ci, const struct radv_shader_stage *stage,
                    const struct radv_shader_binary *bin, const VsInput inputs[32], const uint8_t source_hash[32],
                    const uint8_t options_hash[32], uint32_t *size);
extern const char pdirect_compiler_name[];
