// The PM4 decoder: packet walk, register shadow, text dump, and the check every debug-build submission goes through.
#include "pm4.h"
#include "regs.h"

#include <stdarg.h>
#include <string.h>

typedef struct { uint8_t at, bits; const char *name; } Field;
typedef struct { uint8_t space; uint16_t reg; uint32_t field; uint16_t nfields; const char *name; } Reg;
#include "regdb.inc"

static const Reg *find(int space, uint32_t reg) {
    size_t lo = 0, hi = sizeof REGS / sizeof *REGS;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        const Reg *r = &REGS[mid];
        if (r->space < space || (r->space == space && r->reg < reg)) lo = mid + 1;
        else hi = mid;
    }
    return lo < sizeof REGS / sizeof *REGS && REGS[lo].space == space && REGS[lo].reg == reg ? &REGS[lo] : NULL;
}

const char *pm4_reg_name(int space, uint32_t reg) {
    const Reg *r = find(space, reg);
    return r ? r->name : NULL;
}

int pm4_next(const uint32_t *w, uint32_t n, uint32_t *at, Pkt *p) {
    if (*at >= n) return 0;
    uint32_t h = w[*at];
    *p = (Pkt){h >> 8 & 0xff, *at, 1, w + *at + 1};
    if (h >> 30 == 2) p->op = PKT_NOP;                              // type 2: a one-dword filler
    else if (h >> 30 != 3) return -1;
    else if (h != PKT_NOP1) p->len = (h >> 16 & 0x3fff) + 2;
    if (p->len > n - *at) return -1;
    *at += p->len;
    return 1;
}

// Length limits (header included) of the packets this library emits. 0 = no upper limit.
static const struct { uint8_t op; uint16_t min, max; const char *name; } OPS[] = {
    {PKT_NOP, 1, 0, "NOP"}, {PKT_CLEAR_STATE, 2, 2, "CLEAR_STATE"}, {PKT_INDEX_BUFFER_SIZE, 2, 2, "INDEX_BUFFER_SIZE"},
    {PKT_DISPATCH_DIRECT, 5, 5, "DISPATCH_DIRECT"}, {PKT_DISPATCH_INDIRECT, 3, 3, "DISPATCH_INDIRECT"},
    {PKT_DRAW_INDIRECT, 5, 5, "DRAW_INDIRECT"}, {PKT_DRAW_INDEX_INDIRECT, 5, 5, "DRAW_INDEX_INDIRECT"},
    {PKT_INDEX_BASE, 3, 3, "INDEX_BASE"}, {PKT_DRAW_INDEX_2, 6, 6, "DRAW_INDEX_2"},
    {PKT_SET_BASE, 4, 4, "SET_BASE"}, {PKT_DRAW_INDIRECT_MULTI, 10, 10, "DRAW_INDIRECT_MULTI"},
    {PKT_DRAW_INDEX_INDIRECT_MULTI, 10, 10, "DRAW_INDEX_INDIRECT_MULTI"},
    {PKT_CONTEXT_CONTROL, 3, 3, "CONTEXT_CONTROL"}, {PKT_INDEX_TYPE, 2, 2, "INDEX_TYPE"},
    {PKT_DRAW_INDEX_AUTO, 3, 3, "DRAW_INDEX_AUTO"}, {PKT_NUM_INSTANCES, 2, 2, "NUM_INSTANCES"},
    {PKT_DRAW_INDEX_OFFSET_2, 5, 5, "DRAW_INDEX_OFFSET_2"}, {PKT_WRITE_DATA, 5, 0, "WRITE_DATA"},
    {PKT_WAIT_REG_MEM, 7, 7, "WAIT_REG_MEM"}, {PKT_INDIRECT_BUFFER, 4, 4, "INDIRECT_BUFFER"},
    {PKT_COPY_DATA, 6, 6, "COPY_DATA"}, {PKT_PFP_SYNC_ME, 2, 2, "PFP_SYNC_ME"}, {PKT_EVENT_WRITE, 2, 4, "EVENT_WRITE"},
    {PKT_RELEASE_MEM, 8, 8, "RELEASE_MEM"}, {PKT_DMA_DATA, 7, 7, "DMA_DATA"}, {PKT_ACQUIRE_MEM, 8, 8, "ACQUIRE_MEM"},
    {PKT_SET_CONTEXT_REG, 3, 0, "SET_CONTEXT_REG"}, {PKT_SET_SH_REG, 3, 0, "SET_SH_REG"},
    {PKT_SET_UCONFIG_REG, 3, 0, "SET_UCONFIG_REG"}, {PKT_SET_UCONFIG_REG_INDEX, 3, 0, "SET_UCONFIG_REG_INDEX"},
    {PKT_WAIT_REG_MEM64, 9, 9, "WAIT_REG_MEM64"}, {PKT_SET_SH_REG_INDEX, 3, 0, "SET_SH_REG_INDEX"},
};

const char *pm4_op_name(uint32_t op) {
    for (size_t i = 0; i < sizeof OPS / sizeof *OPS; i++)
        if (OPS[i].op == op) return OPS[i].name;
    return NULL;
}

static int set_space(uint32_t op) {
    switch (op) {
    case PKT_SET_CONTEXT_REG: return SPACE_CX;
    case PKT_SET_SH_REG: case PKT_SET_SH_REG_INDEX: return SPACE_SH;
    case PKT_SET_UCONFIG_REG: case PKT_SET_UCONFIG_REG_INDEX: return SPACE_UC;
    }
    return 0;
}

void pm4_apply(Pm4State *s, const Pkt *p) {
    int space = p->len >= 3 ? set_space(p->op) : 0;
    if (space) {
        uint32_t reg = p->body[0] & 0xffff, limit = space == SPACE_UC ? 0x4000 : 0x400;
        uint32_t *v = space == SPACE_CX ? s->cx : space == SPACE_SH ? s->sh : s->uc;
        uint8_t *set = space == SPACE_CX ? s->cx_set : space == SPACE_SH ? s->sh_set : s->uc_set;
        for (uint32_t i = 0; i + 2 < p->len && reg + i < limit; i++) v[reg + i] = p->body[1 + i], set[reg + i] = 1;
        s->rolled |= space == SPACE_CX;
        return;
    }
    switch (p->op) {
    case PKT_INDEX_BASE: s->index_base[0] = p->body[0], s->index_base[1] = p->body[1]; break;
    case PKT_NUM_INSTANCES: s->instances = p->body[0]; break;
    case PKT_DRAW_INDEX_2: s->index_base[0] = p->body[1], s->index_base[1] = p->body[2]; /* fall through */
    case PKT_DRAW_INDEX_AUTO: case PKT_DRAW_INDEX_OFFSET_2: case PKT_DRAW_INDIRECT: case PKT_DRAW_INDEX_INDIRECT:
    case PKT_DRAW_INDIRECT_MULTI: case PKT_DRAW_INDEX_INDIRECT_MULTI:
        s->draws++, s->rolls += (uint32_t)s->rolled, s->rolled = 0;
        s->index_count = p->op == PKT_DRAW_INDEX_2 ? p->body[3] : p->op == PKT_DRAW_INDEX_AUTO ? p->body[0] : 0;
        break;
    case PKT_DISPATCH_DIRECT: case PKT_DISPATCH_INDIRECT: s->dispatches++; break;
    }
}

void pm4_dump_reg(FILE *f, int space, uint32_t reg, uint32_t value) {
    static const char *const SP[] = {"?", "CX", "SH", "UC"};
    const Reg *r = find(space, reg);
    fprintf(f, "  %s %03x %-34s %08x", SP[space], reg, r ? r->name : "?", value);
    for (uint32_t i = 0; r && r->nfields > 1 && i < r->nfields; i++) {
        const Field *d = &FIELDS[r->field + i];
        uint32_t v = value >> d->at & (d->bits == 32 ? ~0u : (1u << d->bits) - 1);
        if (v) fprintf(f, " %s=%u", d->name, v);
    }
    fputc('\n', f);
}

void pm4_dump(FILE *f, const uint32_t *w, uint32_t n) {
    Pkt p;
    uint32_t at = 0;
    int r;
    while ((r = pm4_next(w, n, &at, &p)) > 0) {
        const char *name = pm4_op_name(p.op);
        int space = p.len >= 3 ? set_space(p.op) : 0;
        fprintf(f, "%06x %s", p.at, name ? name : "UNKNOWN");
        if (!name) fprintf(f, " op %02x", p.op);
        if (w[p.at] & PKT3_COMPUTE && p.op != PKT_NOP) fputs(" compute", f);
        if (space) {
            fputc('\n', f);
            for (uint32_t i = 0; i + 2 < p.len; i++) pm4_dump_reg(f, space, (p.body[0] & 0xffff) + i, p.body[1 + i]);
        } else if (p.op == PKT_NOP) {
            fprintf(f, " %u dwords\n", p.len);
        } else {
            for (uint32_t i = 0; i + 1 < p.len; i++) fprintf(f, " %08x", p.body[i]);
            fputc('\n', f);
        }
    }
    if (r < 0) fprintf(f, "%06x BROKEN header %08x\n", at, w[at]);
}

static int bad(char *err, size_t errn, const Pkt *p, const char *fmt, ...) {
    size_t k = (size_t)snprintf(err, errn, "dword 0x%x, opcode 0x%02x: ", p->at, p->op);
    va_list ap;
    va_start(ap, fmt);
    if (k < errn) vsnprintf(err + k, errn - k, fmt, ap);
    va_end(ap);
    return 0;
}

int pm4_check(const uint32_t *w, uint32_t n, Pm4Mapped mapped, void *ctx, char *err, size_t errn) {
    Pkt p;
    uint32_t at = 0;
    int r, begun = 0;
    uint64_t base[2] = {0, 0};                                      // of the indirect arguments: for draws, for dispatches
    uint64_t index_base = 0;
    uint32_t index_count = 0, index_size = 2;
#define NEED(c, ...) do { if (!(c)) return bad(err, errn, &p, __VA_ARGS__); } while (0)
#define MEM(lo, hi, size, align) do { \
        uint64_t a_ = (uint64_t)(uint32_t)(hi) << 32 | (uint32_t)(lo), s_ = (size); \
        NEED(!(a_ & ((align) - 1)), "address 0x%llx is not aligned to %d", (unsigned long long)a_, (int)(align)); \
        NEED(!mapped || mapped(ctx, a_, s_), "address 0x%llx + 0x%llx is not mapped", (unsigned long long)a_, (unsigned long long)s_); \
    } while (0)
    while ((r = pm4_next(w, n, &at, &p)) > 0) {
        const uint32_t *b = p.body;
        size_t k = 0;
        while (k < sizeof OPS / sizeof *OPS && OPS[k].op != p.op) k++;
        NEED(k < sizeof OPS / sizeof *OPS, "this library never emits it");
        NEED(p.len >= OPS[k].min && (!OPS[k].max || p.len <= OPS[k].max), "%s with %u dwords", OPS[k].name, p.len);
        NEED(p.op != PKT_INDIRECT_BUFFER, "INDIRECT_BUFFER froze a console (docs/hardware-findings.md section 1)");
        int space = set_space(p.op);
        if (space) {
            uint32_t reg = b[0] & 0xffff;
            for (uint32_t i = 0; i + 2 < p.len; i++)
                NEED(pm4_reg_name(space, reg + i), "no register 0x%x in space %d", reg + i, space);
            if (p.op == PKT_SET_UCONFIG_REG_INDEX && reg == UC_VGT_INDEX_TYPE) {
                NEED((b[1] & 3) < 3, "index type %u", b[1]);
                index_size = (b[1] & 3) == 0 ? 2 : (b[1] & 3) == 1 ? 4 : 1;
            }
        }
        switch (p.op) {
        case PKT_CONTEXT_CONTROL: begun = 1; break;
        case PKT_DRAW_INDEX_2: MEM(b[1], b[2], (uint64_t)b[0] * index_size, index_size); /* fall through */
        case PKT_DRAW_INDEX_AUTO: case PKT_DISPATCH_DIRECT:
            NEED(begun, "work before the preamble: a submission starts from reset state");
            break;
        case PKT_SET_BASE:
            NEED(b[0] == 1, "SET_BASE of base %u", b[0]);
            base[w[p.at] >> 1 & 1] = (uint64_t)b[2] << 32 | b[1];
            break;
        case PKT_INDEX_BASE: index_base = (uint64_t)b[1] << 32 | b[0]; break;
        case PKT_INDEX_BUFFER_SIZE: index_count = b[0]; break;
        case PKT_DISPATCH_INDIRECT: case PKT_DRAW_INDIRECT: case PKT_DRAW_INDEX_INDIRECT: case PKT_DRAW_INDIRECT_MULTI: case PKT_DRAW_INDEX_INDIRECT_MULTI: {
            const int compute = p.op == PKT_DISPATCH_INDIRECT, multi = p.op == PKT_DRAW_INDIRECT_MULTI || p.op == PKT_DRAW_INDEX_INDIRECT_MULTI;
            const int indexed = p.op == PKT_DRAW_INDEX_INDIRECT || p.op == PKT_DRAW_INDEX_INDIRECT_MULTI;
            const uint32_t one = compute ? 12 : indexed ? 20 : 16;
            const uint64_t from = base[compute] + b[0];
            NEED(begun, "work before the preamble: a submission starts from reset state");
            NEED(compute == (int)(w[p.at] >> 1 & 1), "the shader type bit is wrong");
            NEED(base[compute], "no SET_BASE before it");
            if (multi) NEED(b[4] && b[7] >= one && !(b[7] & 3), "%u draws, %u bytes apart", b[4], b[7]);
            MEM(from, from >> 32, multi ? (uint64_t)(b[4] - 1) * b[7] + one : one, 4);
            if (multi && b[3] >> 30 & 1) MEM(b[5], b[6], 4, 4);
            if (indexed) MEM(index_base, index_base >> 32, (uint64_t)index_count * index_size, index_size);
            break;
        }
        case PKT_WRITE_DATA: {
            uint32_t dst = b[0] >> 8 & 15;
            NEED(dst == 5 || dst == 0, "WRITE_DATA to destination %u", dst);
            if (dst == 5) MEM(b[1], b[2], (p.len - 4) * 4ull, 4);
            break;
        }
        case PKT_COPY_DATA:   // reading GPU registers faults the title
            NEED((b[0] & 15) == 1 || (b[0] & 15) == 5 || (b[0] & 15) == 9, "COPY_DATA from source %u", b[0] & 15);
            if ((b[0] & 15) == 1) MEM(b[1], b[2], b[0] >> 16 & 1 ? 8 : 4, 4);
            if (!(b[0] >> 8 & 15))                                  // into a register: only what a user SGPR of a compute shader is loaded from
                NEED(b[3] >= 0x2c00 + 0x240 && b[3] < 0x2c00 + 0x250 && !b[4] && !(b[0] >> 16 & 1), "COPY_DATA to register 0x%x", b[3]);
            else MEM(b[3], b[4], b[0] >> 16 & 1 ? 8 : 4, 4);
            break;
        case PKT_WAIT_REG_MEM:
            NEED(b[0] >> 4 & 1, "waits on a register");
            MEM(b[1], b[2], 4, 4);
            break;
        case PKT_WAIT_REG_MEM64: MEM(b[1], b[2], 8, 8); break;
        case PKT_RELEASE_MEM: if (b[1] >> 29) MEM(b[2], b[3], b[1] >> 29 == 1 ? 4 : 8, b[1] >> 29 == 1 ? 4 : 8); break;
        case PKT_DMA_DATA: {
            uint32_t bytes = b[5] & 0x3ffffff, src = b[0] >> 29 & 3;
            NEED(bytes, "a DMA of 0 bytes");
            if (src == 0 || src == 3) MEM(b[1], b[2], bytes, 1);
            MEM(b[3], b[4], bytes, 1);
            break;
        }
        }
    }
    if (r < 0) return bad(err, errn, &p, "header 0x%08x is no packet, or runs past the end", w[at]);
#undef NEED
#undef MEM
    return 1;
}
