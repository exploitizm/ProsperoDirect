// Rewrites a shader's (set, binding) pairs to the tables of our runtime.
//
// const: a uniform buffer is entry `slot` of the constant table.
// res:   anything is at a byte offset in the resource table.
// heap:  the shader reads a 32-bit handle from a uniform buffer: low 20 bits index the global texture heap, high 12 bits
//        the sampler heap (NVN's combined texture handle).
#include "pdirect_cc.h"
#include "nir_builder.h"
#include "nir_deref.h"

typedef struct {
    Job *job;
    nir_variable *heap_tex[MAX_BINDS], *heap_samp;
    bool failed;
} State;

static bool fail(State *s, const char *what, unsigned set, unsigned binding) {
    if (!s->failed) snprintf(s->job->error, sizeof s->job->error, "%s (set %u, binding %u)", what, set, binding);
    return s->failed = true;
}

static Bind *find(State *s, unsigned set, unsigned binding) {
    for (uint32_t i = 0; i < s->job->bind_count; i++)
        if (s->job->bind[i].set == set && s->job->bind[i].binding == binding) return &s->job->bind[i];
    return NULL;
}

static uint8_t kind_of(const nir_variable *var) {
    const struct glsl_type *t = glsl_without_array(var->type);
    const bool buffer = !glsl_type_is_bare_sampler(t) && glsl_get_sampler_dim(t) == GLSL_SAMPLER_DIM_BUF;
    if (glsl_type_is_image(t)) return buffer ? PDIRECT_RES_IMAGE_BUFFER : PDIRECT_RES_IMAGE;
    if (glsl_type_is_bare_sampler(t)) return PDIRECT_RES_SAMPLER;
    if (buffer) return PDIRECT_RES_TEXEL_BUFFER;
    return glsl_type_is_texture(t) ? PDIRECT_RES_TEXTURE : PDIRECT_RES_TEXTURE_SAMPLER;
}

// The handle of element `index` of a heap binding, read from the constant table's buffer.
static nir_def *load_handle(nir_builder *b, const Bind *d, nir_def *index) {
    nir_def *res = nir_vulkan_resource_index(b, 3, 32, nir_imm_int(b, 0), .desc_set = SET_CONST, .binding = d->slot,
                                             .desc_type = nir_descriptor_type_uniform_buffer);
    nir_def *desc = nir_load_vulkan_descriptor(b, 3, 32, res, .desc_type = nir_descriptor_type_uniform_buffer);
    nir_def *at = nir_imm_int(b, d->offset);
    if (index) at = nir_iadd(b, at, nir_imul_imm(b, index, 8));   // handles are 64-bit, the high half is unused
    return nir_load_ubo(b, 1, 32, nir_trim_vector(b, desc, 2), at, .align_mul = 4, .range = ~0,
                        .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
}

// Returns the deref to use instead, or NULL to keep the old one.
static nir_deref_instr *heap_deref(nir_builder *b, State *s, nir_deref_instr *deref, bool sampler) {
    nir_variable *var = nir_deref_instr_get_variable(deref);
    if (!var || var->data.descriptor_set < SET_COUNT_ + 1u) return NULL;     // only bindings marked below
    Bind *d = &s->job->bind[var->data.descriptor_set - (SET_COUNT_ + 1u)];
    nir_def *index = NULL;
    if (deref->deref_type == nir_deref_type_array) {
        index = deref->arr.index.ssa;
        deref = nir_deref_instr_parent(deref);
    }
    if (deref->deref_type != nir_deref_type_var) {
        fail(s, "array of arrays of textures", d->set, d->binding);
        return NULL;
    }
    nir_def *handle = load_handle(b, d, index);
    if (sampler) {
        if (!s->heap_samp) {
            s->heap_samp = nir_variable_create(b->shader, nir_var_uniform, glsl_array_type(glsl_bare_sampler_type(), 4096, 0), "heap_samp");
            s->heap_samp->data.descriptor_set = SET_HEAP_SAMP;
        }
        return nir_build_deref_array(b, nir_build_deref_var(b, s->heap_samp), nir_ushr_imm(b, handle, 20));
    }
    nir_variable **heap = &s->heap_tex[d - s->job->bind];
    if (!*heap) {
        *heap = nir_variable_create(b->shader, var->data.mode, glsl_array_type(glsl_without_array(var->type), 1 << 20, 0), "heap_tex");
        (*heap)->data.descriptor_set = SET_HEAP_TEX;
        (*heap)->data.access = var->data.access;
        (*heap)->data.image.format = var->data.image.format;
    }
    return nir_build_deref_array(b, nir_build_deref_var(b, *heap), nir_iand_imm(b, handle, 0xfffff));
}

static bool lower(nir_builder *b, nir_instr *instr, void *data) {
    State *s = data;
    b->cursor = nir_before_instr(instr);
    if (instr->type == nir_instr_type_tex) {
        nir_tex_instr *tex = nir_instr_as_tex(instr);
        bool progress = false;
        for (unsigned i = 0; i < tex->num_srcs; i++) {
            const bool sampler = tex->src[i].src_type == nir_tex_src_sampler_deref;
            if (!sampler && tex->src[i].src_type != nir_tex_src_texture_deref) continue;
            nir_deref_instr *now = heap_deref(b, s, nir_src_as_deref(tex->src[i].src), sampler);
            if (now) nir_src_rewrite(&tex->src[i].src, &now->def), progress = true;
        }
        return progress;
    }
    if (instr->type != nir_instr_type_intrinsic) return false;
    nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
    if (in->intrinsic == nir_intrinsic_vulkan_resource_index) {
        const unsigned set = nir_intrinsic_desc_set(in), binding = nir_intrinsic_binding(in);
        Bind *d = find(s, set, binding);
        if (!d) return fail(s, "buffer without a bind line", set, binding);
        const bool ubo = nir_intrinsic_desc_type(in) == nir_descriptor_type_uniform_buffer;
        if (d->mode == PDIRECT_BIND_HEAP)
            return fail(s, "buffer bound the wrong way", set, binding);
        const uint8_t kind = d->mode == PDIRECT_BIND_CONST_TABLE ? PDIRECT_RES_UBO : (ubo ? PDIRECT_RES_UBO : PDIRECT_RES_SSBO);
        if (d->kind && d->kind != kind)
            return fail(s, "one binding, two kinds of buffer", set, binding);
        d->kind = kind;
        if (!nir_src_is_const(in->src[0]) || nir_src_as_uint(in->src[0])) return fail(s, "array of buffers", set, binding);
        d->count = 1;
        nir_intrinsic_set_desc_set(in, d->mode == PDIRECT_BIND_CONST_TABLE ? SET_CONST : SET_RES);
        nir_intrinsic_set_binding(in, d->mode == PDIRECT_BIND_CONST_TABLE ? d->slot : d - s->job->bind);
        return true;
    }
    if (nir_intrinsic_infos[in->intrinsic].num_srcs && nir_src_as_deref(in->src[0])) {
        nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
        if (!nir_deref_mode_is_one_of(deref, nir_var_image | nir_var_uniform)) return false;
        nir_deref_instr *now = heap_deref(b, s, deref, false);
        if (now) nir_src_rewrite(&in->src[0], &now->def);
        return now != NULL;
    }
    return false;
}

static uint32_t bytes_of(uint8_t kind) {
    switch (kind) {
    case PDIRECT_RES_TEXTURE: case PDIRECT_RES_IMAGE: return 32;
    case PDIRECT_RES_TEXTURE_SAMPLER: return 48;
    default: return 16;
    }
}

static VkDescriptorType vk_type(uint8_t kind) {
    switch (kind) {
    case PDIRECT_RES_UBO: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case PDIRECT_RES_SSBO: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case PDIRECT_RES_TEXTURE: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    case PDIRECT_RES_SAMPLER: return VK_DESCRIPTOR_TYPE_SAMPLER;
    case PDIRECT_RES_TEXTURE_SAMPLER: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    case PDIRECT_RES_IMAGE: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    case PDIRECT_RES_TEXEL_BUFFER: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    default: return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    }
}

static struct radv_descriptor_set_layout *new_layout(void *mem, uint32_t bindings) {
    struct radv_descriptor_set_layout *l =
        rzalloc_size(mem, sizeof *l + bindings * sizeof(struct radv_descriptor_set_binding_layout));
    l->binding_count = bindings;
    return l;
}

static int bind_order(const void *a, const void *b) {
    const Bind *x = a, *y = b;
    return x->set != y->set ? (int)x->set - y->set : (int)x->binding - y->binding;
}

bool pdirect_lower_bindings(nir_shader *nir, Job *job, struct radv_descriptor_set_layout *layouts[SET_COUNT_]) {
    State s = {.job = job};
    qsort(job->bind, job->bind_count, sizeof *job->bind, bind_order);
    // Textures: resource-table bindings keep their variable; heap bindings are marked by a set number above ours.
    nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image) {
        Bind *d = find(&s, var->data.descriptor_set, var->data.binding);
        if (!d) return !fail(&s, "texture without a bind line", var->data.descriptor_set, var->data.binding);
        if (d->mode == PDIRECT_BIND_CONST_TABLE || (d->kind && d->kind != kind_of(var)))
            return !fail(&s, "texture bound the wrong way", d->set, d->binding);
        d->kind = kind_of(var);
        d->count = MAX2(glsl_get_aoa_size(var->type), 1);
        if (var->data.mode == nir_var_image && !(var->data.access & ACCESS_NON_WRITEABLE)) d->flags |= PDIRECT_RESF_WRITTEN;
        if (d->mode == PDIRECT_BIND_HEAP) var->data.descriptor_set = SET_COUNT_ + 1 + (d - job->bind);
        else var->data.descriptor_set = SET_RES, var->data.binding = d - job->bind;
    }
    nir_shader_instructions_pass(nir, lower, nir_metadata_control_flow, &s);
    if (s.failed) return false;
    nir_remove_dead_derefs(nir);
    nir_remove_dead_variables(nir, nir_var_uniform | nir_var_image, NULL);

    layouts[SET_CONST] = new_layout(nir, CONST_SLOTS);
    for (uint32_t i = 0; i < CONST_SLOTS; i++)
        layouts[SET_CONST]->binding[i] = (struct radv_descriptor_set_binding_layout){
            .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .array_size = 1, .offset = i * 16, .size = 16};
    layouts[SET_RES] = new_layout(nir, MAX_BINDS);
    uint32_t end = 0;
    for (uint32_t i = 0; i < job->bind_count; i++) {
        Bind *d = &job->bind[i];
        if (d->mode != PDIRECT_BIND_RES_TABLE || !d->kind) continue;
        if (d->offset == ~0u) d->offset = end;
        end = MAX2(end, d->offset + bytes_of(d->kind) * d->count);
        layouts[SET_RES]->binding[i] = (struct radv_descriptor_set_binding_layout){
            .type = vk_type(d->kind), .array_size = d->count, .offset = d->offset, .size = bytes_of(d->kind)};
    }
    layouts[SET_HEAP_TEX] = new_layout(nir, 1);
    layouts[SET_HEAP_TEX]->binding[0] = (struct radv_descriptor_set_binding_layout){
        .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .array_size = 1 << 20, .size = 32};
    layouts[SET_HEAP_SAMP] = new_layout(nir, 1);
    layouts[SET_HEAP_SAMP]->binding[0] = (struct radv_descriptor_set_binding_layout){
        .type = VK_DESCRIPTOR_TYPE_SAMPLER, .array_size = 4096, .size = 16};
    return true;
}
