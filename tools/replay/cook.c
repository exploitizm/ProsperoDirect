// Makes a capture ready for the player (cooked.h): resolves the game's own objects, straightens the pages of sparse textures and
// writes plain records.
//   pdirect_cook CAPTURE.zst OUT.cooked [FRAMES [gfx10]]   FRAMES 0: all; gfx10: recorded on a PS5 or another RDNA2 GPU
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cap_gmem.h"
#include "cap_reader.h"
#include "cooked.h"
#include "pdirect/surface.h"
#include "sha256.h"

typedef struct { uint64_t object, guest, bytes; int virtual_; } Pool;
typedef struct {
    FILE *f;
    uint64_t at;
    CookedHeader head;
    CapGmem *g;
    Pool *pool; uint32_t pools, pool_cap;                                // sorted by guest
    const PdirectNvn2Tex **tex; uint32_t tex_cap;                        // by pointer: which stay as long as the reader
    uint32_t *tex_index;
    uint64_t *serial; uint32_t serial_cap;                               // of programs, by index
    CookedTexReg reg[512]; uint32_t regs;
    uint64_t limit, pages, flat, zero, unknown;
    int bad;
} Cook;

static uint8_t vk_format_to_pdirect(int32_t vk_fmt) {
    switch (vk_fmt) {
    case 9:   return PDIRECT_FORMAT_R8_UNORM;
    case 10:  return PDIRECT_FORMAT_R8_SNORM;
    case 13:  return PDIRECT_FORMAT_R8_UINT;
    case 14:  return PDIRECT_FORMAT_R8_SINT;
    case 16:  return PDIRECT_FORMAT_RG8_UNORM;
    case 17:  return PDIRECT_FORMAT_RG8_SNORM;
    case 20:  return PDIRECT_FORMAT_RG8_UINT;
    case 21:  return PDIRECT_FORMAT_RG8_SINT;
    case 37:  return PDIRECT_FORMAT_RGBA8_UNORM;
    case 38:  return PDIRECT_FORMAT_RGBA8_SNORM;
    case 41:  return PDIRECT_FORMAT_RGBA8_UINT;
    case 42:  return PDIRECT_FORMAT_RGBA8_SINT;
    case 43:  return PDIRECT_FORMAT_RGBA8_SRGB;
    case 44:  return PDIRECT_FORMAT_BGRA8_UNORM;
    case 50:  return PDIRECT_FORMAT_BGRA8_SRGB;
    case 64:  return PDIRECT_FORMAT_RGB10A2_UNORM;
    case 68:  return PDIRECT_FORMAT_RGB10A2_UINT;
    case 70:  return PDIRECT_FORMAT_R16_UNORM;
    case 71:  return PDIRECT_FORMAT_R16_SNORM;
    case 74:  return PDIRECT_FORMAT_R16_UINT;
    case 75:  return PDIRECT_FORMAT_R16_SINT;
    case 76:  return PDIRECT_FORMAT_R16_FLOAT;
    case 77:  return PDIRECT_FORMAT_RG16_UNORM;
    case 78:  return PDIRECT_FORMAT_RG16_SNORM;
    case 81:  return PDIRECT_FORMAT_RG16_UINT;
    case 82:  return PDIRECT_FORMAT_RG16_SINT;
    case 83:  return PDIRECT_FORMAT_RG16_FLOAT;
    case 91:  return PDIRECT_FORMAT_RGBA16_UNORM;
    case 92:  return PDIRECT_FORMAT_RGBA16_SNORM;
    case 95:  return PDIRECT_FORMAT_RGBA16_UINT;
    case 96:  return PDIRECT_FORMAT_RGBA16_SINT;
    case 97:  return PDIRECT_FORMAT_RGBA16_FLOAT;
    case 98:  return PDIRECT_FORMAT_R32_UINT;
    case 99:  return PDIRECT_FORMAT_R32_SINT;
    case 100: return PDIRECT_FORMAT_R32_FLOAT;
    case 101: return PDIRECT_FORMAT_RG32_UINT;
    case 102: return PDIRECT_FORMAT_RG32_SINT;
    case 103: return PDIRECT_FORMAT_RG32_FLOAT;
    case 107: return PDIRECT_FORMAT_RGBA32_UINT;
    case 108: return PDIRECT_FORMAT_RGBA32_SINT;
    case 109: return PDIRECT_FORMAT_RGBA32_FLOAT;
    case 122: return PDIRECT_FORMAT_R11G11B10_FLOAT;
    case 123: return PDIRECT_FORMAT_RGB9E5_FLOAT;
    case 124: return PDIRECT_FORMAT_D16_UNORM;
    case 126: return PDIRECT_FORMAT_D32_FLOAT;
    case 127: return PDIRECT_FORMAT_S8_UINT;
    case 130: return PDIRECT_FORMAT_D32_FLOAT_S8_UINT;
    case 131: case 133: return PDIRECT_FORMAT_BC1_UNORM;
    case 132: case 134: return PDIRECT_FORMAT_BC1_SRGB;
    case 135: return PDIRECT_FORMAT_BC2_UNORM;
    case 136: return PDIRECT_FORMAT_BC2_SRGB;
    case 137: return PDIRECT_FORMAT_BC3_UNORM;
    case 138: return PDIRECT_FORMAT_BC3_SRGB;
    case 139: return PDIRECT_FORMAT_BC4_UNORM;
    case 140: return PDIRECT_FORMAT_BC4_SNORM;
    case 141: return PDIRECT_FORMAT_BC5_UNORM;
    case 142: return PDIRECT_FORMAT_BC5_SNORM;
    case 143: return PDIRECT_FORMAT_BC6H_UFLOAT;
    case 144: return PDIRECT_FORMAT_BC6H_SFLOAT;
    case 145: return PDIRECT_FORMAT_BC7_UNORM;
    case 146: return PDIRECT_FORMAT_BC7_SRGB;
    default:  return PDIRECT_FORMAT_NONE;
    }
}


static const uint8_t ZEROS[16];
static void put(Cook *k, const void *p, uint64_t n) { if (n && fwrite(p, 1, n, k->f) != n) k->bad = 1; k->at += n; }
static void begin(Cook *k, uint32_t type, uint64_t bytes) { put(k, &(CookedRecord){type, 0, bytes}, sizeof(CookedRecord)); }
static void end(Cook *k) { put(k, ZEROS, -k->at & 15); }
static void flush(Cook *k) {
    if (!k->regs) return;
    begin(k, COOKED_TEXREG, k->regs * sizeof *k->reg), put(k, k->reg, k->regs * sizeof *k->reg), end(k);
    k->regs = 0;
}
static void record(Cook *k, uint32_t type, const void *a, uint64_t n, const void *b, uint64_t m) {
    flush(k), begin(k, type, n + m), put(k, a, n), put(k, b, m), end(k);
}

// ---- memory ----

static uint32_t pool_from(const Cook *k, uint64_t guest) {
    uint32_t i = 0;
    for (uint32_t hi = k->pools; i < hi;) {
        const uint32_t m = (i + hi) / 2;
        if (k->pool[m].guest + k->pool[m].bytes <= guest) i = m + 1;
        else hi = m;
    }
    return i;
}
static void put_memory(Cook *k, uint64_t guest, uint64_t bytes, const uint8_t *from, uint32_t type) {   // the parts in pools
    for (uint32_t i = pool_from(k, guest); i < k->pools && k->pool[i].guest < guest + bytes; i++) {
        const Pool *q = &k->pool[i];
        if (q->virtual_) continue;
        const uint64_t a = guest > q->guest ? guest : q->guest, b = guest + bytes < q->guest + q->bytes ? guest + bytes : q->guest + q->bytes;
        record(k, type, &(CookedRange){a, b - a}, sizeof(CookedRange), type == COOKED_MEM ? from + (a - guest) : NULL, type == COOKED_MEM ? b - a : 0);
    }
}
static int on_mem(void *c, uint64_t addr, const uint8_t *data, uint64_t len) { Cook *k = c; put_memory(k, addr, len, data, COOKED_MEM); return cap_gmem_write(k->g, addr, data, len); }
static int on_zero(void *c, uint64_t addr, uint64_t len) { Cook *k = c; put_memory(k, addr, len, NULL, COOKED_ZERO); return cap_gmem_zero(k->g, addr, len); }
static int on_pool(void *c, uint64_t object) {
    Cook *k = c;
    PdirectNvn2Pool p = {0};
    cap_gmem_read(k->g, object, &p, sizeof p);
    if (!p.size) return 0;
    if (k->pools == k->pool_cap) {
        k->pool_cap = k->pool_cap ? k->pool_cap * 2 : 1024;
        if (!(k->pool = realloc(k->pool, k->pool_cap * sizeof *k->pool))) return 1;
    }
    const Pool q = {object, p.mem, p.size, (p.flags & PDIRECT_NVN2_POOL_VIRTUAL) != 0};
    const uint32_t at = pool_from(k, p.mem);
    memmove(k->pool + at + 1, k->pool + at, (k->pools++ - at) * sizeof q), k->pool[at] = q;
    if (q.virtual_) return 0;                                            // pools of shader code are kept: textures can lie in them too
    const int hidden = p.flags & PDIRECT_NVN2_POOL_CPU_NO_ACCESS || cap_addr_is_gpu_only(p.mem);
    record(k, COOKED_POOL, &(CookedPool){p.mem, p.size, (p.flags & PDIRECT_NVN2_POOL_PHYSICAL ? POOL_LAZY : 0) | (hidden ? POOL_GPU_ONLY : 0), 0}, sizeof(CookedPool), NULL, 0);
    static uint8_t page[65536];
    for (uint64_t o = 0; o < p.size; o += sizeof page) {                 // what was written before the pool was made
        const uint64_t n = p.size - o < sizeof page ? p.size - o : sizeof page;
        if (!cap_gmem_has_any(k->g, p.mem + o, n)) continue;
        cap_gmem_read(k->g, p.mem + o, page, n);
        record(k, COOKED_MEM, &(CookedRange){p.mem + o, n}, sizeof(CookedRange), page, n);
    }
    return 0;
}
static int on_pool_end(void *c, uint64_t object) { (void)c; fprintf(stderr, "cook: the capture ends pool 0x%llx: not supported\n", (unsigned long long)object); return 1; }
static int on_mapv(void *c, uint64_t object, const CapMappingReq *r, uint64_t n) {
    Cook *k = c;
    PdirectNvn2Pool v = {0}, p;
    cap_gmem_read(k->g, object, &v, sizeof v);
    flush(k), begin(k, COOKED_VIRTUAL, n * sizeof(CookedVirtual));
    for (uint64_t i = 0; i < n; i++) {
        CookedVirtual o = {v.mem + (uint64_t)r[i].virtual_offset, 0, r[i].size};
        if (r[i].physical_pool) memset(&p, 0, sizeof p), cap_gmem_read(k->g, r[i].physical_pool, &p, sizeof p), o.physical = p.mem + (uint64_t)r[i].physical_offset;
        put(k, &o, sizeof o);
    }
    end(k);
    return 0;
}
static int on_written(void *c, uint64_t addr, uint64_t len) { record(c, COOKED_WRITTEN, &(CookedRange){addr, len}, sizeof(CookedRange), NULL, 0); return 0; }

// ---- textures ----

static int on_texreg(void *c, const CapTexReg *r) {
    Cook *k = c;
    if (r->id < 0) return 0;
    k->reg[k->regs++] = (CookedTexReg){(uint32_t)r->id, r->has_view != 0, r->t, r->v};
    if (k->regs == sizeof k->reg / sizeof *k->reg) flush(k);
    return 0;
}
static int on_sampreg(void *c, int32_t id, const PdirectNvn2SampPar *p) { if (id >= 0) record(c, COOKED_SAMPREG, &(CookedSampReg){(uint32_t)id, *p}, sizeof(CookedSampReg), NULL, 0); return 0; }
static int on_texrel(void *c, const PdirectNvn2Tex *t) { record(c, COOKED_TEXREL, t, sizeof *t, NULL, 0); return 0; }
static int on_wtex(void *c, const CapWtex *w, const uint8_t *data) {
    record(c, COOKED_WTEX, &(CookedTexels){.t = w->t, .v = w->v, .r = w->r, .has_view = w->has_view != 0, .row = w->row, .image = w->img, .bytes = w->bytes}, sizeof(CookedTexels), data, w->bytes);
    return 0;
}
static int on_wimg(void *c, const CapWimg *w, const uint8_t *data) {
    record(c, COOKED_WIMG, &(CookedTexels){.t = w->t, .format = vk_format_to_pdirect((int32_t)w->format), .level = w->level, .layer = w->layer, .layers = w->nlayers, .bytes = w->bytes}, sizeof(CookedTexels), data, w->bytes);
    return 0;
}

// The capture holds pages of sparse textures as the GPU it was made on lays out a 64 KiB block; it does not say which GPU that was. Bit by bit
// the address takes x and y by the element's size. GFX12 (RDNA4): 64KB_2D, from Mesa's gfx12SwizzlePattern.h. GFX10.3 (RDNA2, the PS5):
// 64KB_D_T, which Mesa's addrlib gives for every sparse 2D image (asked bit by bit). MIT; docs/research.md, M6.
static const uint16_t PAGE_X[2][5][8] = {
    {{1, 2, 8, 0x40, 0x200, 0x800, 0x2000, 0x8000}, {2, 8, 0x20, 0x80, 0x200, 0x800, 0x2000, 0x8000}, {4, 0x10, 0x40, 0x200, 0x800, 0x2000, 0x8000},
     {8, 0x20, 0x40, 0x200, 0x800, 0x2000, 0x8000}, {0x10, 0x40, 0x200, 0x800, 0x2000, 0x8000}},
    {{1, 2, 4, 0x40, 0x200, 0x800, 0x2400, 0x8100}, {2, 4, 8, 0x80, 0x200, 0x800, 0x2400, 0x8100}, {4, 8, 0x80, 0x200, 0x800, 0x2400, 0x8100},
     {8, 0x20, 0x40, 0x200, 0x800, 0x2400, 0x8100}, {0x10, 0x40, 0x200, 0x800, 0x2400, 0x8100}}};
static const uint16_t PAGE_Y[2][5][8] = {
    {{4, 0x10, 0x20, 0x80, 0x100, 0x400, 0x1000, 0x4000}, {4, 0x10, 0x40, 0x100, 0x400, 0x1000, 0x4000}, {8, 0x20, 0x80, 0x100, 0x400, 0x1000, 0x4000},
     {0x10, 0x80, 0x100, 0x400, 0x1000, 0x4000}, {0x20, 0x80, 0x100, 0x400, 0x1000, 0x4000}},
    {{0x10, 8, 0x20, 0x80, 0x100, 0x400, 0x1800, 0x4200}, {0x10, 0x20, 0x40, 0x100, 0x400, 0x1800, 0x4200}, {0x10, 0x20, 0x40, 0x100, 0x400, 0x1800, 0x4200},
     {0x10, 0x80, 0x100, 0x400, 0x1800, 0x4200}, {0x20, 0x80, 0x100, 0x400, 0x1800, 0x4200}}};
static int page_gpu;                                                     // 0: GFX12, 1: GFX10.3
static uint32_t spread(uint32_t v, const uint16_t *bit) {
    uint32_t r = 0;
    for (int i = 0; v; v >>= 1, i++) r ^= v & 1 ? bit[i] : 0;
    return r;
}
static void straighten(const uint8_t *from, uint8_t *rows, uint32_t log2) {
    const uint32_t w = 256u >> log2 / 2, h = 256u >> (log2 + 1) / 2, n = 1u << log2;
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) memcpy(rows + ((uint64_t)y * w + x) * n, from + (spread(x, PAGE_X[page_gpu][log2]) ^ spread(y, PAGE_Y[page_gpu][log2])), n);
}
static int on_sparse(void *c, const uint8_t *key, uint64_t key_bytes, const uint8_t *data, uint64_t bytes) {
    static uint8_t rows[65536];
    Cook *k = c;
    CookedPage p;
    int32_t vk;
    if (key_bytes < 16 || bytes != sizeof rows) return 1;
    memcpy(&p.physical, key, 8), memcpy(&p.sub, key + 8, 4), memcpy(&vk, key + 12, 4);
    p.format = vk_format_to_pdirect(vk);
    const PdirectFormatInfo f = pdirect_format_info((uint8_t)p.format);
    if (!f.bytes) return k->unknown++, 0;
    k->pages++;
    if (!memcmp(data, data + 16, bytes - 16)) {
        k->flat++;
        if (f.block_log2 && !memcmp(data, ZEROS, 16)) return k->zero++, 0;   // a missing page reads the same
        return record(k, COOKED_FLAT, &p, sizeof p, data, 16), 0;
    }
    uint32_t log2 = 0;
    while (1u << log2 < f.bytes) log2++;
    straighten(data, rows, log2);
    record(k, COOKED_PAGE, &p, sizeof p, rows, sizeof rows);
    return 0;
}

// ---- work ----

static uint32_t texture(Cook *k, const PdirectNvn2Tex *t) {              // its index + 1
    if (!t) return 0;
    if ((k->head.textures + 1) * 2 > k->tex_cap) {
        const uint32_t cap = k->tex_cap ? k->tex_cap * 2 : 4096, was = k->tex_cap;
        const PdirectNvn2Tex **old = k->tex, **n = calloc(cap, sizeof *n);
        uint32_t *index = k->tex_index, *m = calloc(cap, 4);
        if (!n || !m) return k->bad = 1, 0;
        for (uint32_t i = 0; i < was; i++)
            if (old[i]) {
                uint32_t h = (uint32_t)((uintptr_t)old[i] * 0x9E3779B97F4A7C15ull >> 32) & (cap - 1);
                while (n[h]) h = (h + 1) & (cap - 1);
                n[h] = old[i], m[h] = index[i];
            }
        free(old), free(index), k->tex = n, k->tex_index = m, k->tex_cap = cap;
    }
    uint32_t h = (uint32_t)((uintptr_t)t * 0x9E3779B97F4A7C15ull >> 32) & (k->tex_cap - 1);
    for (; k->tex[h]; h = (h + 1) & (k->tex_cap - 1))
        if (k->tex[h] == t) return k->tex_index[h];
    record(k, COOKED_TEX, &(CookedTex){k->head.textures, 0, *t}, sizeof(CookedTex), NULL, 0);
    k->tex[h] = t;
    return k->tex_index[h] = ++k->head.textures;
}
static uint32_t program(Cook *k, uint64_t guest) {                       // its index + 1
    if (!guest) return 0;
    CookedProg c = {.index = k->head.programs};
    cap_gmem_read(k->g, guest, &c.p, sizeof c.p);
    for (uint32_t i = 0; i < k->head.programs; i++)
        if (k->serial[i] == c.p.serial) return i + 1;
    if (k->head.programs == k->serial_cap) {
        k->serial_cap = k->serial_cap ? k->serial_cap * 2 : 256;
        if (!(k->serial = realloc(k->serial, k->serial_cap * 8))) return k->bad = 1, 0;
    }
    uint8_t *constants = NULL;
    uint32_t total = 0;
    for (uint32_t i = 0; i < c.p.nstage && i < 6; i++) {
        uint8_t control[NVN2_CONTROL_BYTES];
        uint32_t size, from = 0, bytes = 0;
        if (!c.p.sd[i].control || !c.p.sd[i].data || !cap_gmem_read(k->g, c.p.sd[i].control, control, sizeof control)) continue;
        const int stage = nvn2_prog_stage_of(control);
        memcpy(&size, control + 0x44, 4);
        uint8_t *code = size && size <= 16 << 20 ? calloc(1, size) : NULL;
        if (!code || stage < 0 || stage >= PDIRECT_NVN2_STAGE_COUNT) { k->bad = 1, free(code); continue; }
        cap_gmem_read(k->g, c.p.sd[i].data, code, size);
        nvn2_prog_key(control, code, nvn2_prog_code_length(control, code, size), c.key[stage]);
        nvn2_prog_const_range(control, &from, &bytes);
        if (bytes && (uint64_t)from + bytes <= size) {
            const uint32_t room = (bytes + 15) & ~15u;
            constants = realloc(constants, total + room);
            memset(constants + total, 0, room), memcpy(constants + total, code + from, bytes);
            c.at[stage] = (uint32_t)sizeof c + total, c.bytes[stage] = bytes, total += room;
        }
        c.stages |= 1u << stage;
        free(code);
    }
    record(k, COOKED_PROG, &c, sizeof c, constants, total);
    free(constants);
    k->serial[k->head.programs] = c.p.serial;
    return ++k->head.programs;
}
static void number(void *c, uint8_t *at, int prog) {
    uint64_t v;
    memcpy(&v, at, 8);
    v = prog ? program(c, v) : texture(c, (const PdirectNvn2Tex *)(uintptr_t)v);
    memcpy(at, &v, 8);
}
static int on_submit(void *c, const CapSubmitRec *r, uint64_t n) {
    Cook *k = c;
    uint64_t bytes = 0, at = 0;
    if (!k->head.loop_at) flush(k), k->head.loop_at = k->at;
    for (uint64_t i = 0; i < n; i++) bytes += (r[i].bytes + 7) & ~7ull;
    uint8_t *a = calloc(1, bytes + n * 8 + 8);
    if (!a) return 1;
    uint64_t *size = (void *)a;
    for (uint64_t i = 0; i < n; i++) {
        size[i] = (r[i].bytes + 7) & ~7ull;
        memcpy(a + n * 8 + at, r[i].ops, r[i].bytes);
        cooked_pointers(a + n * 8 + at, r[i].bytes, number, k);
        at += size[i];
    }
    record(k, COOKED_SUBMIT, &(CookedSubmit){(uint32_t)n, 0}, sizeof(CookedSubmit), a, n * 8 + bytes);
    free(a);
    return k->bad;
}
static int on_present(void *c, const CapPresent *p) {
    Cook *k = c;
    record(k, COOKED_PRESENT, &p->t, sizeof p->t, NULL, 0);
    record(k, COOKED_FRAME, NULL, 0, NULL, 0);                           // what follows belongs to the next picture
    return ++k->head.frames == k->limit;
}
static int on_meta(void *c, const CapMeta *m) { Cook *k = c; k->head.minus_w = m->depth_minus_w != 0, k->head.first_frame = m->first_frame; return 0; }

int main(int argc, char **argv) {
    static Cook k;
    CapReader *r = NULL;
    if (argc < 3) return fprintf(stderr, "usage: pdirect_cook CAPTURE.zst OUT.cooked [FRAMES]\n"), 2;
    page_gpu = argc > 4 && !strcmp(argv[4], "gfx10");
    k.limit = argc > 3 ? strtoull(argv[3], NULL, 0) : 0, k.g = cap_gmem_create(), k.head.magic = COOKED_MAGIC;
    if (cap_reader_open(argv[1], &(CapReaderOpts){0}, &r) || !(k.f = fopen(argv[2], "wb"))) return fprintf(stderr, "cook: cannot open the files\n"), 1;
    setvbuf(k.f, NULL, _IOFBF, 4 << 20);
    put(&k, &k.head, sizeof k.head);
    const CapResult e = cap_reader_run(r, &(CapCallbacks){.on_meta = on_meta, .on_mem = on_mem, .on_zero = on_zero, .on_gpumem = on_mem, .on_pool_init = on_pool, .on_pool_fini = on_pool_end, .on_mapv = on_mapv,
        .on_texreg = on_texreg, .on_sampreg = on_sampreg, .on_texrel = on_texrel, .on_wtex = on_wtex, .on_wimg = on_wimg, .on_gwritten = on_written, .on_sparse = on_sparse, .on_submit = on_submit, .on_present = on_present}, &k);
    flush(&k);
    k.head.bytes = k.at;
    if (fseek(k.f, 0, SEEK_SET) || fwrite(&k.head, sizeof k.head, 1, k.f) != 1 || fclose(k.f)) k.bad = 1;
    printf("%llu frames, %u textures, %u programs, %llu sparse pages (%llu of one value, %llu left out, %llu of unknown formats)\n%llu MiB, %llu of them frames\n", (unsigned long long)k.head.frames, k.head.textures,
           k.head.programs, (unsigned long long)k.pages, (unsigned long long)k.flat, (unsigned long long)k.zero, (unsigned long long)k.unknown, (unsigned long long)(k.at >> 20), (unsigned long long)((k.at - k.head.loop_at) >> 20));
    if (k.bad || (e && !(k.limit && k.head.frames == k.limit))) return fprintf(stderr, "cook: %s %s\n", cap_result_str(e), cap_reader_last_error(r)), 1;
    return 0;
}
