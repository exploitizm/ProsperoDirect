// pdirect-cc: compiles SPIR-V to .agcsh for the console's GPU with Mesa's NIR passes and ACO.
//
//   pdirect-cc [-j THREADS] [-m MIB] [-v] [--keep-unused] JOBS     JOBS is a file, or - for standard input
//
// --keep-unused: mesh shaders also export vertices no triangle uses. Many such groups hang the GPU: for probes only.
// -m: no further shader is begun while the process holds more than this (default 4096). One shader can need over 1 GiB
//
// A job is a block of lines closed by "end":
//   in FILE.spv
//   out FILE.agcsh
//   stage vs|fs|cs|task|mesh
//   bind SET BINDING const SLOT           uniform buffer SLOT of the constant table
//   bind SET BINDING res [OFFSET]         bytes into the resource table; without a number, after the previous one
//   bind SET BINDING heap SLOT OFFSET     texture whose NVN handle is at byte OFFSET of uniform buffer SLOT
//   color_format HEX                      SPI_SHADER_COL_FORMAT, four bits per target
//   wave 32|64                            default: 32 for a mesh shader or if the shader can tell how large a subgroup is, else 64
//   instance_rate MASK, topology points|lines|triangles, samples N (for shaders that read the sample number), export_prim_id 1, export_clip 1,
//   cull 1 (triangles, no memory writes, at most 15 outputs; -v tells whether it was possible), dual_src 1, task 1            mesh: runs after a task shader
//   unwritten_w 1                                               vs: an output component the shader never writes reads 1 in w, not 0
//   compact 1                             mesh: every vertex it puts out belongs to a triangle (else the GPU can hang), so nothing looks for others
//   spec ID VALUE                         a 32-bit specialization constant
// Without any bind line, uniform buffers go to the constant slot of their binding number, the rest to the resource table.
#include "pdirect_cc.h"
#include "ac_descriptors.h"
#include "ac_gpu_info.h"
#include "sid.h"
#include "spirv/nir_spirv.h"
#include "util/mesa-blake3.h"
#include "util/u_atomic.h"
#include "vulkan/util/vk_format.h"
#include "radv_pipeline.h"
#include "vk_debug_report.h"
#include "pdirect_build.h"
#include <execinfo.h>
#include <malloc.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

const char pdirect_compiler_name[] = "pdirect-cc, Mesa " PDIRECT_BUILD;

static struct ac_compiler_info ac;
static struct radv_compiler_info ci;
static struct ac_compiler_info ac_compact;            // the same for shaders that say `compact 1`
static struct radv_compiler_info ci_compact;
static struct vk_debug_report no_listeners;            // SPIR-V messages go here

// What the shader's own sets look like to RADV until pdirect_lower_bindings replaces them: no immutable samplers anywhere.
enum { SOURCE_BINDINGS = 1024 };
static struct radv_descriptor_set_layout *source_layout;

static void init_compiler(void) {
    source_layout = calloc(1, sizeof *source_layout + SOURCE_BINDINGS * sizeof source_layout->binding[0]);
    source_layout->binding_count = SOURCE_BINDINGS;
    mtx_init(&no_listeners.callbacks_mutex, mtx_plain);
    list_inithead(&no_listeners.callbacks);
    ac = (struct ac_compiler_info){
        .gfx_level = GFX10_3,
        .max_waves_per_simd = 16, .num_physical_sgprs_per_simd = 108 * 16, .num_physical_wave64_vgprs_per_simd = 512,
        .num_simd_per_compute_unit = 2, .min_sgpr_alloc = 108, .max_sgpr_alloc = 108, .sgpr_alloc_granularity = 108,
        .min_wave64_vgpr_alloc = 8, .max_vgpr_alloc = 256, .wave64_vgpr_alloc_granularity = 8, .wave64_vgpr_encode_granularity = 4,
        .lds_size_per_workgroup = 64 * 1024,
        .has_fast_fma32 = 1, .has_fma_mix = 1, .has_packed_math_16bit = 1, .has_3d_cube_border_color_mipmap = 1,
        .has_ngg_fully_culled_bug = 1, .has_smem_with_null_prt_bug = 1, .has_desc_resource_level = 1,
        .gfx10_1_workarounds = 1, .scratch_mubuf = 1,
    };
    ci = (struct radv_compiler_info){
        .ac = &ac,
        .hw = {.address32_hi = 2, .pdirect_vertex_format_in_desc = 1},
        .key = {.use_ngg = 1, .use_ngg_culling = 1, .nggc_max_ps_params = 15,    // `cull 1` decides; 15 is all the field holds
                .load_grid_size_from_user_sgpr = 1, .enable_custom_border_on_compute_queue = 1,
                .no_implicit_varying_subgroup_size = 1, .force_aniso = -1,
                .ge_wave_size = 64, .ps_wave_size = 64, .cs_wave_size = 64, .rt_wave_size = 64},
        .debug = {.family = CHIP_GFX1013, .debug_report = &no_listeners},
        .cache_disabled = true,
        .sampled_image_desc_size = 32, .combined_image_sampler_desc_size = 32, .combined_image_sampler_offset = 32,
        .sampler_descriptor_size = 16, .sampler_descriptor_alignment = 16, .image_descriptor_size = 32, .image_descriptor_alignment = 32,
        .buffer_descriptor_size = 16, .buffer_descriptor_alignment = 16,
        .subgroup_size = 64, .min_subgroup_size = 32, .max_subgroup_size = 64,
    };
    static const SpvCapability CAPS[] = {
        SpvCapabilityMatrix, SpvCapabilityShader, SpvCapabilityInputAttachment, SpvCapabilitySampled1D, SpvCapabilityImage1D,
        SpvCapabilitySampledBuffer, SpvCapabilityImageBuffer, SpvCapabilityImageQuery, SpvCapabilityDerivativeControl,
        SpvCapabilityFloat64, SpvCapabilityInt64, SpvCapabilityInt16, SpvCapabilityInt8, SpvCapabilityFloat16,
        SpvCapabilityInt64Atomics, SpvCapabilityImageGatherExtended, SpvCapabilityStorageImageMultisample,
        SpvCapabilityClipDistance, SpvCapabilityCullDistance, SpvCapabilityImageCubeArray, SpvCapabilitySampledCubeArray,
        SpvCapabilitySampleRateShading, SpvCapabilityImageMSArray, SpvCapabilityStorageImageExtendedFormats,
        SpvCapabilityInterpolationFunction, SpvCapabilityMinLod, SpvCapabilitySampledImageArrayDynamicIndexing,
        SpvCapabilityUniformBufferArrayDynamicIndexing, SpvCapabilityStorageBufferArrayDynamicIndexing,
        SpvCapabilityStorageImageArrayDynamicIndexing, SpvCapabilityStorageImageReadWithoutFormat,
        SpvCapabilityStorageImageWriteWithoutFormat, SpvCapabilityMultiViewport, SpvCapabilityShaderLayer,
        SpvCapabilityShaderViewportIndex, SpvCapabilityShaderViewportIndexLayerEXT, SpvCapabilityDrawParameters, SpvCapabilityGroupNonUniform,
        SpvCapabilityGroupNonUniformVote, SpvCapabilityGroupNonUniformArithmetic, SpvCapabilityGroupNonUniformBallot,
        SpvCapabilityGroupNonUniformShuffle, SpvCapabilityGroupNonUniformShuffleRelative, SpvCapabilityGroupNonUniformClustered,
        SpvCapabilityGroupNonUniformQuad, SpvCapabilitySubgroupBallotKHR, SpvCapabilitySubgroupVoteKHR, SpvCapabilityStorageBuffer16BitAccess,
        SpvCapabilityUniformAndStorageBuffer16BitAccess, SpvCapabilityStoragePushConstant16, SpvCapabilityStorageInputOutput16,
        SpvCapabilityStorageBuffer8BitAccess, SpvCapabilityUniformAndStorageBuffer8BitAccess, SpvCapabilityStoragePushConstant8,
        SpvCapabilityDenormPreserve, SpvCapabilityDenormFlushToZero, SpvCapabilitySignedZeroInfNanPreserve, SpvCapabilityRoundingModeRTE,
        SpvCapabilityRoundingModeRTZ, SpvCapabilityFloatControls2, SpvCapabilityShaderNonUniform, SpvCapabilityRuntimeDescriptorArray,
        SpvCapabilitySampledImageArrayNonUniformIndexing, SpvCapabilityStorageBufferArrayNonUniformIndexing,
        SpvCapabilityUniformTexelBufferArrayDynamicIndexing, SpvCapabilityStorageTexelBufferArrayDynamicIndexing,
        SpvCapabilityPhysicalStorageBufferAddresses, SpvCapabilityVulkanMemoryModel, SpvCapabilityVulkanMemoryModelDeviceScope,
        SpvCapabilityDemoteToHelperInvocation, SpvCapabilityDotProduct, SpvCapabilityDotProductInputAll,
        SpvCapabilityDotProductInput4x8Bit, SpvCapabilityDotProductInput4x8BitPacked, SpvCapabilityMeshShadingEXT,
        SpvCapabilityStencilExportEXT, SpvCapabilitySampleMaskPostDepthCoverage, SpvCapabilityImageReadWriteLodAMD,
        SpvCapabilityFragmentMaskAMD, SpvCapabilityImageGatherBiasLodAMD, SpvCapabilityWorkgroupMemoryExplicitLayoutKHR,
        SpvCapabilityGeometryStreams, SpvCapabilityComputeDerivativeGroupLinearKHR, SpvCapabilityComputeDerivativeGroupQuadsKHR,
    };
    for (uint32_t i = 0; i < ARRAY_SIZE(CAPS); i++) spirv_capabilities_set(&ci.spirv_caps, CAPS[i], true);
    radv_get_nir_options(&ci);
    ac_compact = ac, ac_compact.mesh_keep_unused = 1;
    ci_compact = ci, ci_compact.ac = &ac_compact;
}

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *size = ftell(f);
    rewind(f);
    void *p = malloc(*size + 4);
    if (fread(p, 1, *size, f) != *size) free(p), p = NULL;
    fclose(f);
    return p;
}

// RADV asks this for every stage; without ray tracing it is the entry point.
nir_function_impl *radv_get_rt_shader_entrypoint(nir_shader *shader);
nir_function_impl *radv_get_rt_shader_entrypoint(nir_shader *shader) { return nir_shader_get_entrypoint(shader); }

// Whether the result depends on the subgroup size. NVN code expects 32 threads; quad operations work with any size.
static bool sees_subgroup(const uint32_t *w, size_t n) {
    for (size_t i = 5; i < n && w[i] >> 16; i += w[i] >> 16) {
        const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op >= SpvOpGroupNonUniformElect && op <= SpvOpGroupNonUniformLogicalXor) return true;
        if (op == SpvOpSubgroupBallotKHR || op == SpvOpSubgroupFirstInvocationKHR || (op >= SpvOpSubgroupAllKHR && op <= SpvOpSubgroupReadInvocationKHR)) return true;
        if (op == SpvOpDecorate && len == 4 && i + 3 < n && w[i + 2] == SpvDecorationBuiltIn) {
            const uint32_t b = w[i + 3];
            if ((b >= SpvBuiltInSubgroupSize && b <= SpvBuiltInSubgroupLocalInvocationId) || (b >= SpvBuiltInSubgroupEqMask && b <= SpvBuiltInSubgroupLtMask)) return true;
        }
    }
    return false;
}

#define FAIL(...) return snprintf(job->error, sizeof job->error, __VA_ARGS__), false

// No bind lines: uniform buffers by binding number, everything else in the resource table.
static bool default_bindings(Job *job, nir_shader *nir) {
    nir_foreach_function_impl (impl, nir)
        nir_foreach_block (block, impl)
            nir_foreach_instr (instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                if (in->intrinsic != nir_intrinsic_vulkan_resource_index) continue;
                const bool ubo = nir_intrinsic_desc_type(in) == nir_descriptor_type_uniform_buffer;
                Bind d = {.set = nir_intrinsic_desc_set(in), .binding = nir_intrinsic_binding(in),
                          .mode = ubo ? PDIRECT_BIND_CONST_TABLE : PDIRECT_BIND_RES_TABLE, .slot = nir_intrinsic_binding(in), .offset = ~0u};
                bool known = false;
                for (uint32_t i = 0; i < job->bind_count; i++) known |= job->bind[i].set == d.set && job->bind[i].binding == d.binding;
                if (known) continue;
                if (ubo && (d.set || d.binding >= CONST_SLOTS)) FAIL("uniform buffer %u.%u needs a bind line", d.set, d.binding);
                if (job->bind_count == MAX_BINDS) FAIL("more than %u bindings", MAX_BINDS);
                job->bind[job->bind_count++] = d;
            }
    nir_foreach_variable_with_modes (var, nir, nir_var_uniform | nir_var_image) {
        if (job->bind_count == MAX_BINDS) FAIL("more than %u bindings", MAX_BINDS);
        job->bind[job->bind_count++] = (Bind){.set = var->data.descriptor_set, .binding = var->data.binding, .mode = PDIRECT_BIND_RES_TABLE, .offset = ~0u};
    }
    return true;
}

static void state_key(const Job *job, const nir_shader *nir, struct radv_graphics_state_key *k) {
    memset(k, 0, sizeof *k);
    k->lib_flags = 0xf;                                         // nothing is missing; pdirect_unlinked says what is separate
    k->pdirect_unlinked = 1;
    k->pdirect_export_prim_id = job->export_prim_id, k->pdirect_export_clip_dists = job->export_clip;
    k->ia.topology = job->topology == 1 ? V_008958_DI_PT_POINTLIST : job->topology == 2 ? V_008958_DI_PT_LINELIST : V_008958_DI_PT_TRILIST;
    k->vi.attributes_valid = ~0u;
    k->vi.instance_rate_inputs = job->instance_rate;
    for (uint32_t i = 0; i < MAX_VERTEX_ATTRIBS; i++) {
        k->vi.instance_rate_divisors[i] = 1, k->vi.vertex_attribute_bindings[i] = i;
        k->vi.vertex_attribute_formats[i] = PIPE_FORMAT_R32G32B32A32_FLOAT;     // unused: the format is in the descriptor
    }
    k->rs.polygon_mode = VK_POLYGON_MODE_FILL;
    k->rs.skip_all_ngg_culling = !job->cull;
    k->ms.rasterization_samples = job->samples > 1 ? job->samples : 0;
    uint32_t col = job->color_format;
    if (col == ~0u && nir->info.stage == MESA_SHADER_FRAGMENT) {
        col = 0;
        nir_foreach_shader_out_variable (var, nir) {
            const int at = mesa_frag_result_get_color_index(var->data.location);
            if (at < 0) continue;
            const enum glsl_base_type t = glsl_get_base_type(glsl_without_array(var->type));
            const uint32_t f = t == GLSL_TYPE_UINT || t == GLSL_TYPE_UINT16 ? V_028714_SPI_SHADER_UINT16_ABGR :
                               t == GLSL_TYPE_INT || t == GLSL_TYPE_INT16 ? V_028714_SPI_SHADER_SINT16_ABGR : V_028714_SPI_SHADER_FP16_ABGR;
            for (uint32_t i = 0; i < glsl_count_attribute_slots(var->type, false) && at + i < 8; i++) col |= f << 4 * (at + i);
        }
    }
    k->ps.epilog.spi_shader_col_format = col;
    k->ps.epilog.mrt0_is_dual_src = job->dual_src;
    for (uint32_t i = 0; i < MAX_RTS; i++) {
        k->ps.epilog.color_map[i] = i;
        if (col >> 4 * i & 15) k->ps.epilog.colors_needed |= 15u << 4 * i;
    }
}

static void vertex_inputs(const nir_shader *nir, VsInput in[32]) {
    nir_foreach_shader_in_variable (var, nir) {
        const int at = var->data.location - VERT_ATTRIB_GENERIC0;
        const struct glsl_type *t = glsl_without_array_or_matrix(var->type);
        const enum glsl_base_type b = glsl_get_base_type(t);
        for (uint32_t i = 0; i < glsl_count_attribute_slots(var->type, true); i++)
            if (at + (int)i >= 0 && at + i < 32) {
                in[at + i].mask |= BITFIELD_MASK(glsl_get_components(t)) << var->data.location_frac & 15;
                in[at + i].base = b == GLSL_TYPE_INT || b == GLSL_TYPE_INT16 || b == GLSL_TYPE_INT8 ? 1 :
                                  b == GLSL_TYPE_UINT || b == GLSL_TYPE_UINT16 || b == GLSL_TYPE_UINT8 ? 2 : 0;
            }
    }
}

static void hash_options(const Job *job, uint8_t out[BLAKE3_OUT_LEN]) {
    struct mesa_blake3 h;
    _mesa_blake3_init(&h);
    _mesa_blake3_update(&h, pdirect_compiler_name, sizeof pdirect_compiler_name);
    _mesa_blake3_update(&h, &job->stage, sizeof job->stage);
    for (uint32_t i = 0; i < job->bind_count; i++) {
        const Bind *d = &job->bind[i];
        const uint32_t w[] = {d->set, d->binding, d->mode, d->slot, d->offset};
        _mesa_blake3_update(&h, w, sizeof w);
    }
    const uint32_t w[] = {job->color_format, job->instance_rate, job->topology, job->wave, job->export_prim_id, job->export_clip,
                          job->cull, job->samples, job->dual_src, job->task, job->spec_count, job->unwritten_w};
    _mesa_blake3_update(&h, w, sizeof w);
    _mesa_blake3_update(&h, job->spec_id, 4 * job->spec_count);
    _mesa_blake3_update(&h, job->spec_value, 4 * job->spec_count);
    _mesa_blake3_final(&h, out);
}

// An output component a vertex shader never writes keeps what an earlier draw left at that place of the parameter memory, and
// a pixel shader that reads it changes with the draws before it: one leaf shader of a game did, in its alpha test. Vulkan
// calls it undefined. Here every vec4 output starts as (0, 0, 0, w), which costs nothing where the shader writes all of it. w is
// 0, as Mesa takes it when it links both stages, or 1 with `unwritten_w 1`. Returns a new module, or NULL without memory.
static uint32_t *fill_outputs(const uint32_t *in, size_t words, float w, size_t *out_words) {
    const uint32_t bound = in[3];
    uint8_t *located = calloc(bound, 1);
    uint32_t *out = malloc((words + words / 4 + 16) * 4);         // one word more for each variable of four
    uint32_t type_float = 0, vec4 = 0, pointer = 0, ones = 0;
    size_t n = 5;
    if (!located || !out) return free(located), free(out), NULL;
    memcpy(out, in, 20);
    for (size_t i = 5; i < words;) {
        const uint32_t op = in[i] & 0xffff, len = in[i] >> 16, *a = &in[i + 1];
        if (!len || len > words - i) { memcpy(out + n, in + i, (words - i) * 4), n += words - i; break; }     // Mesa refuses it
        if (op == SpvOpDecorate && len >= 4 && a[1] == SpvDecorationLocation && a[0] < bound) located[a[0]] = 1;
        else if (op == SpvOpTypeFloat && len >= 3 && a[1] == 32) type_float = a[0];
        else if (op == SpvOpTypeVector && len == 4 && a[1] == type_float && type_float && a[2] == 4) vec4 = a[0];
        else if (op == SpvOpTypePointer && len == 4 && a[1] == SpvStorageClassOutput && a[2] == vec4 && vec4) pointer = a[0];
        const bool fill = op == SpvOpVariable && len == 4 && pointer && a[0] == pointer && a[2] == SpvStorageClassOutput && a[1] < bound && located[a[1]];
        if (fill && !ones) {
            const uint32_t c[] = {4 << 16 | SpvOpConstant, type_float, bound, 0, 4 << 16 | SpvOpConstant, type_float, bound + 1, fui(w),
                                  7 << 16 | SpvOpConstantComposite, vec4, ones = bound + 2, bound, bound, bound, bound + 1};
            memcpy(out + n, c, sizeof c), n += ARRAY_SIZE(c), out[3] = bound + 3;
        }
        memcpy(out + n, in + i, len * 4), n += len;
        if (fill) out[n - len] = 5 << 16 | SpvOpVariable, out[n++] = ones;
        i += len;
    }
    free(located);
    *out_words = n;
    return out;
}

static bool compile(Job *job) {
    uint8_t source_hash[BLAKE3_OUT_LEN], options_hash[BLAKE3_OUT_LEN];
    size_t size = 0;
    uint32_t *spirv = read_file(job->in, &size);
    if (!spirv) FAIL("cannot read %s", job->in);
    if (size < 20 || size % 4 || spirv[0] != SpvMagicNumber) return free(spirv), snprintf(job->error, sizeof job->error, "no SPIR-V"), false;
    _mesa_blake3_compute(spirv, size, source_hash);
    if (job->stage == MESA_SHADER_VERTEX) {
        size_t words;
        uint32_t *filled = fill_outputs(spirv, size / 4, (float)job->unwritten_w, &words);
        if (!filled) return free(spirv), snprintf(job->error, sizeof job->error, "no memory"), false;
        free(spirv), spirv = filled, size = words * 4;
    }
    if (!job->wave) job->wave = job->stage == MESA_SHADER_MESH || sees_subgroup(spirv, size / 4) ? 32 : 64;

    hash_options(job, options_hash);
    struct radv_shader_stage *stages = calloc(MESA_VULKAN_SHADER_STAGES, sizeof *stages);
    for (uint32_t i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) stages[i].stage = MESA_SHADER_NONE;
    VkSpecializationMapEntry map[32];
    for (uint32_t i = 0; i < job->spec_count; i++) map[i] = (VkSpecializationMapEntry){job->spec_id[i], 4 * i, 4};
    const VkSpecializationInfo spec = {job->spec_count, map, 4 * job->spec_count, job->spec_value};
    struct radv_shader_stage *st = &stages[job->stage];
    *st = (struct radv_shader_stage){
        .stage = job->stage, .next_stage = MESA_SHADER_NONE, .entrypoint = "main", .spec_info = job->spec_count ? &spec : NULL,
        .spirv = {.data = (const char *)spirv, .size = size},
        .key = {.subgroup_required_size = job->wave / 32, .vertex_robustness1 = 1, .has_task_shader = job->task}};
    if (job->stage == MESA_SHADER_VERTEX || job->stage == MESA_SHADER_MESH) st->next_stage = MESA_SHADER_FRAGMENT;

    st->layout.num_sets = MAX_SETS;
    for (uint32_t i = 0; i < MAX_SETS; i++) st->layout.set[i].layout = source_layout;

    bool ok = false;
    struct radv_shader_binary *binaries[MESA_VULKAN_SHADER_STAGES] = {0}, *bin = NULL, *gs_copy = NULL;
    struct radv_shader_debug_info *dbg = calloc(MESA_VULKAN_SHADER_STAGES + 1, sizeof *dbg);
    const struct radv_spirv_to_nir_options options = {.lower_view_index_to_zero = 1};
    st->nir = radv_shader_spirv_to_nir(&ci, st, &options, false);
    if (!st->nir) {
        snprintf(job->error, sizeof job->error, "the SPIR-V was refused");
        goto out;
    }
    VsInput inputs[32] = {0};
    if (job->stage == MESA_SHADER_VERTEX) vertex_inputs(st->nir, inputs);
    if (!job->bind_count && !default_bindings(job, st->nir)) goto out;
    struct radv_descriptor_set_layout *layouts[SET_COUNT_];
    if (!pdirect_lower_bindings(st->nir, job, layouts)) goto out;
    st->layout = (struct radv_shader_layout){.num_sets = SET_COUNT_};
    for (uint32_t i = 0; i < SET_COUNT_; i++) st->layout.set[i].layout = layouts[i];

    if (job->stage == MESA_SHADER_COMPUTE) {                    // radv_compile_cs without its first step
        NIR_PASS(_, st->nir, ac_nir_lower_indirect_derefs);
        NIR_PASS(_, st->nir, nir_lower_vars_to_ssa);
        radv_optimize_nir(st->nir, false);
        radv_nir_shader_info_init(st->stage, MESA_SHADER_NONE, &st->info);
        radv_nir_shader_info_pass(&ci, st->nir, &st->layout, &st->key, NULL, RADV_PIPELINE_COMPUTE, false, &st->info);
        radv_declare_shader_args(&ci, NULL, st, MESA_SHADER_NONE, dbg);
        st->info.user_sgprs_locs = st->args.user_sgprs_locs;
        st->info.inline_push_constant_mask = st->args.ac.inline_push_const_mask;
        radv_postprocess_nir(&ci, NULL, st);
        bin = radv_shader_nir_to_asm(&ci, st, &st->nir, 1, NULL);
    } else {
        struct radv_graphics_state_key key;
        state_key(job, st->nir, &key);
        radv_graphics_shaders_compile(job->compact ? &ci_compact : &ci, NULL, stages, &key, false, NULL, false, dbg, binaries, &dbg[MESA_VULKAN_SHADER_STAGES], &gs_copy);
        bin = binaries[job->stage];
    }
    if (!bin) {
        snprintf(job->error, sizeof job->error, "no code came out");
        goto out;
    }
    if (st->args.user_sgprs_locs.shader_data[AC_UD_INDIRECT_DESCRIPTORS].sgpr_idx >= 0) {
        snprintf(job->error, sizeof job->error, "too many user registers");
        goto out;
    }
    if (job->stage == MESA_SHADER_MESH && st->info.ms.needs_ms_scratch_ring) {
        snprintf(job->error, sizeof job->error, "its outputs do not fit into shared memory, and there is no ring for them");
        goto out;
    }
    uint32_t bytes;
    void *file = pdirect_write(job, &ci, st, bin, inputs, source_hash, options_hash, &bytes);
    if (!file) goto out;
    PdirectShader check;
    const PdirectShResult r = pdirect_sh_open(file, bytes, &check);
    if (r) {
        snprintf(job->error, sizeof job->error, "our own reader refuses the result: %s", pdirect_sh_result_name(r));
    } else if (job->out) {
        FILE *f = fopen(job->out, "wb");
        ok = f && fwrite(file, 1, bytes, f) == bytes;
        if (f && fclose(f)) ok = false;
        if (!ok) snprintf(job->error, sizeof job->error, "cannot write %s", job->out);
    } else ok = true;
    free(file);
out:
    free(bin);
    ralloc_free(st->nir);
    free(dbg);
    free(stages);
    free(spirv);
    return ok;
}

static Job *jobs;
static uint32_t job_count, next_job;

static bool parse(FILE *f) {
    char line[4096], word[9][64];
    uint32_t cap = 0, at = 0;
    Job *j = NULL;
    while (fgets(line, sizeof line, f)) {
        at++;
        line[strcspn(line, "\r\n")] = 0;
        const int n = sscanf(line, "%63s %63s %63s %63s %63s %63s", word[0], word[1], word[2], word[3], word[4], word[5]);
        if (n < 1 || *word[0] == '#') continue;
        if (!j) {
            if (job_count == cap) jobs = realloc(jobs, (cap = cap ? 2 * cap : 256) * sizeof *jobs);
            j = &jobs[job_count++];
            *j = (Job){.stage = MESA_SHADER_NONE, .color_format = ~0u, .topology = 3, .samples = 1};
        }
        const char *k = word[0];
        const uint32_t v = n > 1 ? strtoul(word[1], NULL, 0) : 0;
        if (!strcmp(k, "end")) {
            if (!j->in || j->stage == MESA_SHADER_NONE) return fprintf(stderr, "line %u: a job needs in and stage\n", at), false;
            j = NULL;
        } else if (!strcmp(k, "in") && n > 1) j->in = strdup(line + 3);
        else if (!strcmp(k, "out") && n > 1) j->out = strdup(line + 4);
        else if (!strcmp(k, "stage") && n == 2) {
            static const struct { const char *name; mesa_shader_stage s; } S[] = {{"vs", MESA_SHADER_VERTEX}, {"fs", MESA_SHADER_FRAGMENT},
                {"cs", MESA_SHADER_COMPUTE}, {"task", MESA_SHADER_TASK}, {"mesh", MESA_SHADER_MESH}};
            for (uint32_t i = 0; i < ARRAY_SIZE(S); i++) if (!strcmp(word[1], S[i].name)) j->stage = S[i].s;
        } else if (!strcmp(k, "bind") && n >= 4 && j->bind_count < MAX_BINDS) {
            Bind *d = &j->bind[j->bind_count++];
            *d = (Bind){.set = v, .binding = strtoul(word[2], NULL, 0), .offset = ~0u};
            const uint32_t a = n > 4 ? strtoul(word[4], NULL, 0) : ~0u, b = n > 5 ? strtoul(word[5], NULL, 0) : ~0u;
            if (!strcmp(word[3], "const") && a < CONST_SLOTS) d->mode = PDIRECT_BIND_CONST_TABLE, d->slot = a;
            else if (!strcmp(word[3], "res")) d->mode = PDIRECT_BIND_RES_TABLE, d->offset = a;
            else if (!strcmp(word[3], "heap") && a < CONST_SLOTS && b < 65536) d->mode = PDIRECT_BIND_HEAP, d->slot = a, d->offset = b;
            else return fprintf(stderr, "line %u: %s\n", at, line), false;
        } else if (!strcmp(k, "spec") && n == 3 && j->spec_count < 32) {
            j->spec_id[j->spec_count] = v, j->spec_value[j->spec_count++] = strtoul(word[2], NULL, 0);
        } else if (!strcmp(k, "topology") && n == 2) j->topology = *word[1] == 'p' ? 1 : *word[1] == 'l' ? 2 : 3;
        else if (!strcmp(k, "color_format") && n == 2) j->color_format = v;
        else if (!strcmp(k, "instance_rate") && n == 2) j->instance_rate = v;
        else if (!strcmp(k, "wave") && n == 2 && (v == 32 || v == 64)) j->wave = v;
        else if (!strcmp(k, "samples") && n == 2) j->samples = v;
        else if (!strcmp(k, "export_prim_id") && n == 2) j->export_prim_id = v;
        else if (!strcmp(k, "export_clip") && n == 2) j->export_clip = v;
        else if (!strcmp(k, "cull") && n == 2) j->cull = v;
        else if (!strcmp(k, "dual_src") && n == 2) j->dual_src = v;
        else if (!strcmp(k, "task") && n == 2) j->task = v;
        else if (!strcmp(k, "compact") && n == 2 && v < 2) j->compact = v;
        else if (!strcmp(k, "unwritten_w") && n == 2 && v < 2) j->unwritten_w = v;
        else return fprintf(stderr, "line %u: %s\n", at, line), false;
    }
    if (j) return fprintf(stderr, "the last job has no end\n"), false;
    return true;
}

static _Thread_local const char *current;
static void crashed(int sig) {
    void *frames[24];
    dprintf(2, "pdirect-cc: signal %d in %s\n", sig, current ? current : "set-up");
    backtrace_symbols_fd(frames, backtrace(frames, 24), 2);
    _exit(3);
}

static uint32_t limit_mib = 4096, running;

static uint32_t resident_mib(void) {
    unsigned long total = 0, resident = 0;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        if (fscanf(f, "%lu %lu", &total, &resident) != 2) resident = 0;
        fclose(f);
    }
    return resident * (sysconf(_SC_PAGESIZE) / 1024) / 1024;
}
// A few shaders need a hundred times the memory of the others, and malloc keeps what each thread once had. Without this, 14
// threads came to hold 12 GiB, and the PC ran out of memory.
static void wait_for_memory(void) {
    while (resident_mib() > limit_mib) {
        malloc_trim(0);
        if (resident_mib() <= limit_mib || !p_atomic_read(&running)) return;
        usleep(20000);
    }
}

static void *worker(void *unused) {
    for (uint32_t i; (i = p_atomic_inc_return(&next_job) - 1) < job_count;) {
        wait_for_memory();
        p_atomic_inc(&running);
        current = jobs[i].in;
        if (compile(&jobs[i])) *jobs[i].error = 0;
        else if (!*jobs[i].error) strcpy(jobs[i].error, "failed");
        p_atomic_dec(&running);
        if (resident_mib() > limit_mib / 4) malloc_trim(0);
    }
    return NULL;
}

int main(int argc, char **argv) {
    uint32_t threads = 1, bad = 0;
    bool verbose = false, keep_unused = false;
    const char *path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-j") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) limit_mib = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v")) verbose = true;
        else if (!strcmp(argv[i], "--keep-unused")) keep_unused = true;               // probes only: this can hang the GPU
        else path = argv[i];
    }
    if (!path || !threads || threads > 256) return fprintf(stderr, "usage: pdirect-cc [-j THREADS] [-m MIB] [-v] [--keep-unused] JOBS\n"), 2;
    FILE *f = strcmp(path, "-") ? fopen(path, "r") : stdin;
    if (!f || !parse(f)) return fprintf(stderr, "cannot read the jobs in %s\n", path), 2;
    signal(SIGSEGV, crashed), signal(SIGABRT, crashed), signal(SIGFPE, crashed), signal(SIGILL, crashed), signal(SIGBUS, crashed);
    glsl_type_singleton_init_or_ref();
    init_compiler();
    ac.mesh_keep_unused = keep_unused;
    pthread_t t[256];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64 << 20);
    for (uint32_t i = 0; i < threads; i++) pthread_create(&t[i], &attr, worker, NULL);
    for (uint32_t i = 0; i < threads; i++) pthread_join(t[i], NULL);
    for (uint32_t i = 0; i < job_count; i++) {
        const Job *j = &jobs[i];
        bad += !!*j->error;
        if (*j->error) printf("FAIL %s: %s\n", j->in, j->error);
        else if (verbose) printf("ok %s wave %u code %u sgprs %u vgprs %u scratch %u lds %u file %u%s\n", j->in, j->wave, j->code_bytes, j->sgprs, j->vgprs, j->scratch, j->lds, j->file_bytes, j->culls ? " culls" : "");
    }
    printf("%u shaders, %u failed\n", job_count, bad);
    glsl_type_singleton_decref();
    return bad ? 1 : 0;
}
