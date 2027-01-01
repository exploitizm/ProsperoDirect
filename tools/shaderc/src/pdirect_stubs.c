// RADV functions the linked code names but this compiler never reaches: pipeline cache, ray tracing, shader printf and
// immediate samplers. Reaching one is a bug, so each aborts by name. The prototypes do not matter to the linker.
#include <stdio.h>
#include <stdlib.h>

#define NEVER(name) \
    __attribute__((noreturn)) void name(void); \
    void name(void) { fputs("pdirect-cc: reached " #name "\n", stderr); abort(); }
NEVER(radv_build_token_begin)
NEVER(radv_build_token_end)
NEVER(radv_build_printf_args)
NEVER(radv_hash_graphics_spirv_to_nir)
NEVER(radv_make_sampler_descriptor)
NEVER(radv_pipeline_cache_insert_nir)
NEVER(radv_pipeline_cache_lookup_nir)
