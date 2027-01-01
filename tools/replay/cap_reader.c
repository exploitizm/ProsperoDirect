#include "cap_reader.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#define CAP_DEFAULT_MAX_RECORD (512ULL << 20)
#define CAP_MAX_SUBMIT_RECS    (1000000ULL)

typedef struct {
    PdirectNvn2Tex **slots;
    size_t   cap;
    size_t   count;
} PinTable;

struct CapReader {
    FILE     *f;
    ZSTD_DCtx *z;
    uint8_t  *src;
    uint8_t  *dst;
    size_t    src_cap, src_n, src_pos;
    size_t    dst_cap, dst_n, dst_pos;
    uint64_t  rec_left;

    uint8_t  *scratch;
    size_t    scratch_cap;

    CapReaderOpts  opts;
    CapReaderStats stats;
    PinTable       pins;

    uint8_t **retained;
    size_t    retained_n;
    size_t    retained_cap;

    char last_err[256];
};

static void set_err(CapReader *r, const char *fmt, ...) {
    if (!r) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(r->last_err, sizeof r->last_err, fmt, ap);
    va_end(ap);
}

const char *cap_result_str(CapResult r) {
    switch (r) {
    case CAP_OK:                 return "ok";
    case CAP_ERR_IO:             return "io error";
    case CAP_ERR_OOM:            return "out of memory";
    case CAP_ERR_ZSTD:           return "zstd error";
    case CAP_ERR_EOF:            return "unexpected eof";
    case CAP_ERR_BAD_MAGIC:      return "bad magic";
    case CAP_ERR_BAD_VERSION:    return "unsupported version";
    case CAP_ERR_BAD_RECORD:     return "malformed record";
    case CAP_ERR_BAD_OP_STREAM:  return "malformed op stream";
    case CAP_ERR_BAD_FIXUP:      return "malformed texture fixup";
    case CAP_ERR_CALLBACK_ABORT: return "aborted by callback";
    default:                     return "unknown error";
    }
}

const char *cap_rec_name(uint32_t type) {
    static const char *const names[] = {
        "NONE", "META", "MEM", "ZERO", "POOL_INIT", "POOL_FINI", "MAPV",
        "TEXREG", "SAMPREG", "TEXREL", "PROGREL", "SUBMIT", "PRESENT",
        "WTEX", "GWRITTEN", "FINISH", "FRAME", "END", "GPUMEM", "SPARSE", "WIMG"
    };
    return type <= CAP_LAST ? names[type] : "UNKNOWN";
}

const char *cap_op_name(uint32_t op) {
    static const char *const names[] = {
        "END", "JUMP", "BEGIN", "CALL",
        "SIGNAL_EVENT", "REPORT_COUNTER", "COPY_B2B", "UPDATE_UB",
        "SET_RT", "CLEAR_COLOR", "CLEAR_DS", "VIEWPORTS", "SCISSOR", "DEPTH_RANGE",
        "BIND_PROGRAM", "BIND_STATE", "BIND_VATTR", "BIND_VSTREAM", "BIND_VBUF",
        "BIND_UBO", "BIND_SSBO", "BIND_TEX", "BIND_SAMP",
        "STENCIL", "POLY_OFFSET", "DRAW", "DRAW_IDX", "DISPATCH", "BARRIER",
        "SET_TEX_POOL", "SET_SAMP_POOL", "COPY_B2T", "COPY_STRIDE", "BLEND_COLOR",
        "COPY_T2B", "BIND_IMG", "COPY_T2T", "RESET_COUNTER", "CLEAR_TEX",
        "DEPTH_CLAMP", "RENDER_ENABLE", "RASTER_DISCARD", "RENDER_COND",
        "PRIM_RESTART", "DRAW_IDX_IND", "DISPATCH_IND", "CLEAR_BUF",
        "DRAW_MESH", "ALPHA_REF", "WAIT_EVENT", "QUEUE", "PUSH_CONST"
    };
    _Static_assert(sizeof(names) / sizeof(names[0]) == PDIRECT_NVN2_OP_COUNT, "cap_op_name table length");
    return op < PDIRECT_NVN2_OP_COUNT ? names[op] : "UNKNOWN";
}

const char *cap_target_name(int32_t target) {
    static const char *const names[] = {
        "1D", "2D", "3D", "1D_ARRAY", "2D_ARRAY", "2D_MS",
        "2D_MS_ARRAY", "RECT", "CUBE", "CUBE_ARRAY", "BUFFER"
    };
    return (target >= 0 && target < PDIRECT_NVN2_TARGET_COUNT) ? names[target] : "UNKNOWN";
}

const char *cap_prim_name(int32_t prim) {
    static const char *const names[] = {
        "POINTS", "LINES", "LINE_LOOP", "LINE_STRIP", "TRIANGLES",
        "TRIANGLE_STRIP", "TRIANGLE_FAN", "QUADS", "QUAD_STRIP", "POLYGON",
        "LINES_ADJ", "LINE_STRIP_ADJ", "TRIANGLES_ADJ", "TRIANGLE_STRIP_ADJ", "PATCHES"
    };
    return (prim >= 0 && prim < 15) ? names[prim] : "UNKNOWN";
}

const char *cap_stage_name(int32_t stage) {
    static const char *const names[] = {
        "VS", "FS", "GS", "TCS", "TES", "CS", "TASK", "MESH"
    };
    return (stage >= 0 && stage < PDIRECT_NVN2_STAGE_COUNT) ? names[stage] : "UNKNOWN";
}

const char *cap_format_name(int32_t fmt) {
    static const char *const names[0x9D] = {
        [0x00] = "NONE",
        [0x01] = "R8",           [0x02] = "R8SN",         [0x03] = "R8UI",         [0x04] = "R8I",
        [0x05] = "R16F",         [0x06] = "R16",          [0x07] = "R16SN",        [0x08] = "R16UI",
        [0x09] = "R16I",         [0x0A] = "R32F",         [0x0B] = "R32UI",        [0x0C] = "R32I",
        [0x0D] = "RG8",          [0x0E] = "RG8SN",        [0x0F] = "RG8UI",        [0x10] = "RG8I",
        [0x11] = "RG16F",        [0x12] = "RG16",         [0x13] = "RG16SN",       [0x14] = "RG16UI",
        [0x15] = "RG16I",        [0x16] = "RG32F",        [0x17] = "RG32UI",       [0x18] = "RG32I",
        [0x19] = "RGB8",         [0x1A] = "RGB8SN",       [0x1B] = "RGB8UI",       [0x1C] = "RGB8I",
        [0x1D] = "RGB16F",       [0x1E] = "RGB16",        [0x1F] = "RGB16SN",      [0x20] = "RGB16UI",
        [0x21] = "RGB16I",       [0x22] = "RGB32F",       [0x23] = "RGB32UI",      [0x24] = "RGB32I",
        [0x25] = "RGBA8",        [0x26] = "RGBA8SN",      [0x27] = "RGBA8UI",      [0x28] = "RGBA8I",
        [0x29] = "RGBA16F",      [0x2A] = "RGBA16",       [0x2B] = "RGBA16SN",     [0x2C] = "RGBA16UI",
        [0x2D] = "RGBA16I",      [0x2E] = "RGBA32F",      [0x2F] = "RGBA32UI",     [0x30] = "RGBA32I",
        [0x31] = "STENCIL8",     [0x32] = "DEPTH16",      [0x33] = "DEPTH24",      [0x34] = "DEPTH32F",
        [0x35] = "DEPTH24_S8",   [0x36] = "DEPTH32F_S8",  [0x37] = "RGBX8_SRGB",   [0x38] = "RGBA8_SRGB",
        [0x39] = "RGBA4",        [0x3A] = "RGB5",         [0x3B] = "RGB5A1",       [0x3C] = "RGB565",
        [0x3D] = "RGB10A2",      [0x3E] = "RGB10A2UI",    [0x3F] = "R11G11B10F",   [0x40] = "RGB9E5F",
        [0x41] = "RGB_DXT1",     [0x42] = "RGBA_DXT1",    [0x43] = "RGBA_DXT3",    [0x44] = "RGBA_DXT5",
        [0x45] = "RGB_DXT1_SRGB",[0x46] = "RGBA_DXT1_SRGB",[0x47]= "RGBA_DXT3_SRGB",[0x48]= "RGBA_DXT5_SRGB",
        [0x49] = "RGTC1_UNORM",  [0x4A] = "RGTC1_SNORM",  [0x4B] = "RGTC2_UNORM",  [0x4C] = "RGTC2_SNORM",
        [0x4D] = "BPTC_UNORM",   [0x4E] = "BPTC_SRGB",    [0x4F] = "BPTC_SFLOAT",  [0x50] = "BPTC_UFLOAT",
        [0x51] = "R8_UI2F",      [0x52] = "R8_I2F",       [0x53] = "R16_UI2F",     [0x54] = "R16_I2F",
        [0x55] = "R32_UI2F",     [0x56] = "R32_I2F",      [0x57] = "RG8_UI2F",     [0x58] = "RG8_I2F",
        [0x59] = "RG16_UI2F",    [0x5A] = "RG16_I2F",     [0x5B] = "RG32_UI2F",    [0x5C] = "RG32_I2F",
        [0x5D] = "RGB8_UI2F",    [0x5E] = "RGB8_I2F",     [0x5F] = "RGB16_UI2F",   [0x60] = "RGB16_I2F",
        [0x61] = "RGB32_UI2F",   [0x62] = "RGB32_I2F",    [0x63] = "RGBA8_UI2F",   [0x64] = "RGBA8_I2F",
        [0x65] = "RGBA16_UI2F",  [0x66] = "RGBA16_I2F",   [0x67] = "RGBA32_UI2F",  [0x68] = "RGBA32_I2F",
        [0x69] = "RGB10A2SN",    [0x6A] = "RGB10A2I",     [0x6B] = "RGB10A2_UI2F", [0x6C] = "RGB10A2_I2F",
        [0x6D] = "RGBX8",        [0x6E] = "RGBX8SN",      [0x6F] = "RGBX8UI",      [0x70] = "RGBX8I",
        [0x71] = "RGBX16F",      [0x72] = "RGBX16",       [0x73] = "RGBX16SN",     [0x74] = "RGBX16UI",
        [0x75] = "RGBX16I",      [0x76] = "RGBX32F",      [0x77] = "RGBX32UI",     [0x78] = "RGBX32I",
        [0x79] = "ASTC_4x4",     [0x7A] = "ASTC_5x4",     [0x7B] = "ASTC_5x5",     [0x7C] = "ASTC_6x5",
        [0x7D] = "ASTC_6x6",     [0x7E] = "ASTC_8x5",     [0x7F] = "ASTC_8x6",     [0x80] = "ASTC_8x8",
        [0x81] = "ASTC_10x5",    [0x82] = "ASTC_10x6",    [0x83] = "ASTC_10x8",    [0x84] = "ASTC_10x10",
        [0x85] = "ASTC_12x10",   [0x86] = "ASTC_12x12",   [0x87] = "ASTC_4x4_SRGB",[0x88] = "ASTC_5x4_SRGB",
        [0x89] = "ASTC_5x5_SRGB",[0x8A] = "ASTC_6x5_SRGB",[0x8B] = "ASTC_6x6_SRGB",[0x8C] = "ASTC_8x5_SRGB",
        [0x8D] = "ASTC_8x6_SRGB",[0x8E] = "ASTC_8x8_SRGB",[0x8F] = "ASTC_10x5_SRGB",[0x90]= "ASTC_10x6_SRGB",
        [0x91] = "ASTC_10x8_SRGB",[0x92]= "ASTC_10x10_SRGB",[0x93]="ASTC_12x10_SRGB",[0x94]="ASTC_12x12_SRGB",
        [0x95] = "BGR565",       [0x96] = "BGR5",         [0x97] = "BGR5A1",       [0x98] = "A1BGR5",
        [0x99] = "BGRX8",        [0x9A] = "BGRA8",        [0x9B] = "BGRX8_SRGB",   [0x9C] = "BGRA8_SRGB"
    };
    if (fmt >= 0 && fmt < 0x9D && names[fmt]) return names[fmt];
    return "UNKNOWN_FMT";
}

// ---- Pin table (deduplicated PdirectNvn2Tex* per serial, valid for reader lifetime) ----
static const PdirectNvn2Tex *pin_tex(CapReader *r, const PdirectNvn2Tex *t) {
    PinTable *pt = &r->pins;
    if (pt->count * 2 >= pt->cap) {
        size_t old_cap = pt->cap;
        PdirectNvn2Tex **old = pt->slots;
        size_t new_cap = old_cap ? old_cap * 2 : 4096;
        PdirectNvn2Tex **ns = (PdirectNvn2Tex **)calloc(new_cap, sizeof *ns);
        if (!ns) return NULL;
        for (size_t i = 0; i < old_cap; i++) {
            if (!old[i]) continue;
            size_t k = (size_t)(old[i]->serial * 0x9e3779b97f4a7c15ULL) & (new_cap - 1);
            while (ns[k]) k = (k + 1) & (new_cap - 1);
            ns[k] = old[i];
        }
        free(old);
        pt->slots = ns;
        pt->cap = new_cap;
    }
    size_t mask = pt->cap - 1;
    size_t k = (size_t)(t->serial * 0x9e3779b97f4a7c15ULL) & mask;
    for (; pt->slots[k]; k = (k + 1) & mask) {
        if (pt->slots[k]->serial == t->serial) return pt->slots[k];
    }
    PdirectNvn2Tex *copy = (PdirectNvn2Tex *)malloc(sizeof *copy);
    if (!copy) return NULL;
    *copy = *t;
    pt->slots[k] = copy;
    pt->count++;
    r->stats.pinned_textures = pt->count;
    return copy;
}

static void pin_table_free(PinTable *pt) {
    for (size_t i = 0; i < pt->cap; i++) free(pt->slots[i]);
    free(pt->slots);
    pt->slots = NULL;
    pt->cap = 0;
    pt->count = 0;
}

static int retain_buf(CapReader *r, uint8_t *buf) {
    if (r->retained_n == r->retained_cap) {
        size_t nc = r->retained_cap ? r->retained_cap * 2 : 256;
        uint8_t **nb = (uint8_t **)realloc(r->retained, nc * sizeof *nb);
        if (!nb) return -1;
        r->retained = nb;
        r->retained_cap = nc;
    }
    r->retained[r->retained_n++] = buf;
    return 0;
}

// ---- Streaming zstd helpers ----
static CapResult pull_bytes(CapReader *r, void *out, size_t n, size_t *got_out) {
    size_t got = 0;
    uint8_t *dst = (uint8_t *)out;
    while (got < n) {
        if (r->dst_pos == r->dst_n) {
            r->dst_pos = r->dst_n = 0;
            for (;;) {
                if (r->src_pos == r->src_n) {
                    r->src_n = fread(r->src, 1, r->src_cap, r->f);
                    r->src_pos = 0;
                    if (!r->src_n) {
                        if (ferror(r->f)) {
                            set_err(r, "file read error");
                            return CAP_ERR_IO;
                        }
                        if (got_out) *got_out = got;
                        return CAP_OK;
                    }
                }
                ZSTD_inBuffer zi = {r->src, r->src_n, r->src_pos};
                ZSTD_outBuffer zo = {r->dst, r->dst_cap, 0};
                size_t zr = ZSTD_decompressStream(r->z, &zo, &zi);
                if (ZSTD_isError(zr)) {
                    set_err(r, "zstd decompress error: %s", ZSTD_getErrorName(zr));
                    return CAP_ERR_ZSTD;
                }
                r->src_pos = zi.pos;
                r->dst_n = zo.pos;
                if (zo.pos > 0) break;
                // Guard against infinite loop if stream ends with no output.
                if (zi.pos == zi.size && feof(r->f)) {
                    if (got_out) *got_out = got;
                    return CAP_OK;
                }
            }
        }
        size_t avail = r->dst_n - r->dst_pos;
        size_t take = avail < (n - got) ? avail : (n - got);
        if (dst) memcpy(dst + got, r->dst + r->dst_pos, take);
        r->dst_pos += take;
        got += take;
    }
    if (got_out) *got_out = got;
    return CAP_OK;
}

static CapResult read_exact(CapReader *r, void *out, uint64_t n) {
    if (n > r->rec_left) {
        set_err(r, "record overread: wanted %llu bytes, %llu left",
                (unsigned long long)n, (unsigned long long)r->rec_left);
        return CAP_ERR_BAD_RECORD;
    }
    uint8_t *dst = (uint8_t *)out;
    uint64_t rem = n;
    while (rem > 0) {
        size_t chunk = rem > (16ULL << 20) ? (16ULL << 20) : (size_t)rem;
        size_t got = 0;
        CapResult cr = pull_bytes(r, dst, chunk, &got);
        if (cr != CAP_OK) return cr;
        if (got != chunk) {
            set_err(r, "unexpected EOF inside record (wanted %zu, got %zu)", chunk, got);
            return CAP_ERR_EOF;
        }
        if (dst) dst += chunk;
        rem -= chunk;
        r->rec_left -= chunk;
    }
    return CAP_OK;
}

static CapResult skip_remaining(CapReader *r) {
    if (!r->rec_left) return CAP_OK;
    return read_exact(r, NULL, r->rec_left);
}

static CapResult ensure_scratch(CapReader *r, uint64_t need) {
    if (need > r->opts.max_record_bytes) {
        set_err(r, "record payload %llu exceeds max_record_bytes %llu",
                (unsigned long long)need, (unsigned long long)r->opts.max_record_bytes);
        return CAP_ERR_BAD_RECORD;
    }
    if (need <= r->scratch_cap) return CAP_OK;
    size_t nc = r->scratch_cap ? r->scratch_cap : 65536;
    while (nc < need) {
        if (nc > (SIZE_MAX / 2)) {
            nc = (size_t)need;
            break;
        }
        nc *= 2;
    }
    if (nc < need) nc = (size_t)need;
    uint8_t *p = (uint8_t *)realloc(r->scratch, nc);
    if (!p) {
        set_err(r, "out of memory allocating %zu-byte scratch buffer", nc);
        return CAP_ERR_OOM;
    }
    r->scratch = p;
    r->scratch_cap = nc;
    return CAP_OK;
}

// ---- Op-stream validation & walker ----
CapResult cap_validate_op_stream(const uint8_t *ops, uint64_t bytes, uint64_t *out_op_count) {
    if (!ops || bytes < sizeof(PdirectNvn2OpHdr) || (bytes & 7ULL) != 0) return CAP_ERR_BAD_OP_STREAM;
    uint64_t pos = 0;
    uint64_t count = 0;
    while (pos < bytes) {
        if (bytes - pos < sizeof(PdirectNvn2OpHdr)) return CAP_ERR_BAD_OP_STREAM;
        PdirectNvn2OpHdr h;
        memcpy(&h, ops + pos, sizeof h);
        if (h.size < sizeof(PdirectNvn2OpHdr) || (h.size & 7u) != 0 || h.size > bytes - pos) {
            return CAP_ERR_BAD_OP_STREAM;
        }
        pos += h.size;
        count++;
        if (h.op == PDIRECT_NVN2_OP_END) {
            if (out_op_count) *out_op_count = count;
            return pos == bytes ? CAP_OK : CAP_ERR_BAD_OP_STREAM;
        }
    }
    return CAP_ERR_BAD_OP_STREAM;
}

CapResult cap_walk_ops(const uint8_t *ops, uint64_t bytes, CapOpVisitFn fn, void *ctx) {
    if (!ops || !fn || bytes < sizeof(PdirectNvn2OpHdr) || (bytes & 7ULL) != 0) return CAP_ERR_BAD_OP_STREAM;
    uint64_t pos = 0;
    while (pos < bytes) {
        if (bytes - pos < sizeof(PdirectNvn2OpHdr)) return CAP_ERR_BAD_OP_STREAM;
        PdirectNvn2OpHdr h;
        memcpy(&h, ops + pos, sizeof h);
        if (h.size < sizeof(PdirectNvn2OpHdr) || (h.size & 7u) != 0 || h.size > bytes - pos) {
            return CAP_ERR_BAD_OP_STREAM;
        }
        int cb_rc = fn(ctx, &h, ops + pos + sizeof(PdirectNvn2OpHdr), (uint64_t)h.size - sizeof(PdirectNvn2OpHdr));
        if (cb_rc != 0) return CAP_ERR_CALLBACK_ABORT;
        pos += h.size;
        if (h.op == PDIRECT_NVN2_OP_END) return pos == bytes ? CAP_OK : CAP_ERR_BAD_OP_STREAM;
    }
    return CAP_ERR_BAD_OP_STREAM;
}

// ---- Public reader lifecycle ----
CapResult cap_reader_open(const char *path, const CapReaderOpts *opts, CapReader **out) {
    if (!path || !out) return CAP_ERR_IO;
    *out = NULL;
    CapReader *r = (CapReader *)calloc(1, sizeof *r);
    if (!r) return CAP_ERR_OOM;

    if (opts) r->opts = *opts;
    if (r->opts.max_record_bytes == 0) r->opts.max_record_bytes = CAP_DEFAULT_MAX_RECORD;

    r->f = fopen(path, "rb");
    if (!r->f) {
        free(r);
        return CAP_ERR_IO;
    }
    r->z = ZSTD_createDCtx();
    r->src_cap = ZSTD_DStreamInSize();
    r->dst_cap = ZSTD_DStreamOutSize() * 8;
    r->src = (uint8_t *)malloc(r->src_cap);
    r->dst = (uint8_t *)malloc(r->dst_cap);
    if (!r->z || !r->src || !r->dst) {
        cap_reader_close(r);
        return CAP_ERR_OOM;
    }
    *out = r;
    return CAP_OK;
}

void cap_reader_stats(const CapReader *r, CapReaderStats *out) {
    if (!out) return;
    if (!r) {
        memset(out, 0, sizeof *out);
        return;
    }
    *out = r->stats;
}

const char *cap_reader_last_error(const CapReader *r) {
    return r ? r->last_err : "null reader";
}

void cap_reader_close(CapReader *r) {
    if (!r) return;
    if (r->f) fclose(r->f);
    if (r->z) ZSTD_freeDCtx(r->z);
    free(r->src);
    free(r->dst);
    free(r->scratch);
    for (size_t i = 0; i < r->retained_n; i++) free(r->retained[i]);
    free(r->retained);
    pin_table_free(&r->pins);
    free(r);
}

static CapResult handle_submit(CapReader *r, const CapCallbacks *cb, void *ctx) {
    int64_t n = 0;
    CapResult cr = read_exact(r, &n, sizeof n);
    if (cr != CAP_OK) return cr;
    if (n < 0 || (uint64_t)n > CAP_MAX_SUBMIT_RECS) {
        set_err(r, "invalid submit handle count %lld", (long long)n);
        return CAP_ERR_BAD_RECORD;
    }
    if (!cb || !cb->on_submit) {
        // Still skip cleanly if caller does not want submits.
        return skip_remaining(r);
    }

    CapSubmitRec *recs = (CapSubmitRec *)calloc((size_t)n + 1, sizeof *recs);
    uint8_t **owned = (uint8_t **)calloc((size_t)n + 1, sizeof *owned);
    if (!recs || !owned) {
        free(recs);
        free(owned);
        set_err(r, "oom allocating %lld submit records", (long long)n);
        return CAP_ERR_OOM;
    }

    uint64_t i = 0;
    for (; i < (uint64_t)n; i++) {
        uint64_t hd[2] = {0, 0};
        cr = read_exact(r, hd, sizeof hd);
        if (cr != CAP_OK) goto fail;
        uint64_t bytes = hd[0];
        uint64_t nfix = hd[1];
        if (bytes < sizeof(PdirectNvn2OpHdr) || bytes > r->rec_left || bytes > r->opts.max_record_bytes) {
            set_err(r, "invalid recording byte length %llu", (unsigned long long)bytes);
            cr = CAP_ERR_BAD_RECORD;
            goto fail;
        }
        uint64_t fix_entry_bytes = 4ULL + (uint64_t)sizeof(PdirectNvn2Tex);
        if (nfix > (r->rec_left - bytes) / fix_entry_bytes) {
            set_err(r, "invalid recording fixup count %llu", (unsigned long long)nfix);
            cr = CAP_ERR_BAD_FIXUP;
            goto fail;
        }
        uint8_t *rec = (uint8_t *)malloc((size_t)((bytes + 15ULL) & ~15ULL));
        if (!rec) {
            set_err(r, "oom allocating %llu-byte recording", (unsigned long long)bytes);
            cr = CAP_ERR_OOM;
            goto fail;
        }
        owned[i] = rec;
        cr = read_exact(r, rec, bytes);
        if (cr != CAP_OK) goto fail;

        uint32_t *offs = NULL;
        if (nfix > 0) {
            offs = (uint32_t *)malloc((size_t)nfix * sizeof(uint32_t));
            if (!offs) {
                set_err(r, "oom allocating %llu fixup offsets", (unsigned long long)nfix);
                cr = CAP_ERR_OOM;
                goto fail;
            }
            cr = read_exact(r, offs, nfix * 4ULL);
            if (cr != CAP_OK) {
                free(offs);
                goto fail;
            }
            for (uint64_t k = 0; k < nfix; k++) {
                PdirectNvn2Tex t;
                cr = read_exact(r, &t, sizeof t);
                if (cr != CAP_OK) {
                    free(offs);
                    goto fail;
                }
                if ((uint64_t)offs[k] > bytes || bytes - (uint64_t)offs[k] < sizeof(const PdirectNvn2Tex *)) {
                    set_err(r, "fixup offset %u out of bounds for %llu-byte recording",
                            offs[k], (unsigned long long)bytes);
                    free(offs);
                    cr = CAP_ERR_BAD_FIXUP;
                    goto fail;
                }
                const PdirectNvn2Tex *pinned = pin_tex(r, &t);
                if (!pinned) {
                    free(offs);
                    set_err(r, "oom pinning texture serial %llu", (unsigned long long)t.serial);
                    cr = CAP_ERR_OOM;
                    goto fail;
                }
                memcpy(rec + offs[k], &pinned, sizeof pinned);
            }
            free(offs);
        }

        cr = cap_validate_op_stream(rec, bytes, NULL);
        if (cr != CAP_OK) {
            set_err(r, "invalid op stream in submit recording %llu (%llu bytes)",
                    (unsigned long long)i, (unsigned long long)bytes);
            goto fail;
        }
        recs[i].ops = rec;
        recs[i].bytes = bytes;
        recs[i].nfix = nfix;
    }

    if (r->rec_left != 0) {
        set_err(r, "trailing %llu bytes in CAP_SUBMIT", (unsigned long long)r->rec_left);
        cr = CAP_ERR_BAD_RECORD;
        goto fail;
    }

    if (r->opts.retain_submit_buffers) {
        for (uint64_t k = 0; k < (uint64_t)n; k++) {
            if (retain_buf(r, owned[k]) != 0) {
                set_err(r, "oom retaining submit buffer");
                cr = CAP_ERR_OOM;
                goto fail;
            }
            owned[k] = NULL;
        }
    }

    if (cb->on_submit(ctx, recs, (uint64_t)n) != 0) {
        cr = CAP_ERR_CALLBACK_ABORT;
    }

fail:
    for (uint64_t k = 0; k < (uint64_t)n; k++) free(owned[k]);
    free(owned);
    free(recs);
    return cr;
}

CapResult cap_reader_run(CapReader *r, const CapCallbacks *cb, void *ctx) {
    if (!r) return CAP_ERR_IO;

    int seen_meta = 0;
    for (;;) {
        CapResult cr = skip_remaining(r);
        if (cr != CAP_OK) return cr;

        CapHdr h;
        size_t got = 0;
        cr = pull_bytes(r, &h, sizeof h, &got);
        if (cr != CAP_OK) return cr;
        if (got == 0) {
            if (!seen_meta) {
                set_err(r, "empty capture stream");
                return CAP_ERR_EOF;
            }
            return CAP_OK;
        }
        if (got != sizeof h) {
            set_err(r, "truncated record header (%zu of %zu bytes)", got, sizeof h);
            return CAP_ERR_EOF;
        }

        r->rec_left = h.size;
        r->stats.total_records++;
        r->stats.total_uncompressed_bytes += sizeof h + h.size;
        if (h.type <= CAP_LAST) {
            r->stats.rec_count[h.type]++;
            r->stats.rec_bytes[h.type] += h.size;
        } else {
            r->stats.unknown_records++;
        }

        if (cb && cb->on_record_hdr && cb->on_record_hdr(ctx, &h) != 0) {
            return CAP_ERR_CALLBACK_ABORT;
        }

        if (h.type == CAP_END) {
            if (!seen_meta) {
                set_err(r, "CAP_END before CAP_META");
                return CAP_ERR_BAD_RECORD;
            }
            return skip_remaining(r);
        }

        if (!seen_meta) {
            if (h.type != CAP_META || h.size < sizeof(CapMeta)) {
                set_err(r, "expected CAP_META first, got type %u size %llu",
                        h.type, (unsigned long long)h.size);
                return CAP_ERR_BAD_RECORD;
            }
            CapMeta m;
            cr = read_exact(r, &m, sizeof m);
            if (cr != CAP_OK) return cr;
            if (m.magic != CAP_MAGIC) {
                set_err(r, "bad capture magic 0x%016llx", (unsigned long long)m.magic);
                return CAP_ERR_BAD_MAGIC;
            }
            if (m.version != CAP_VERSION) {
                set_err(r, "unsupported capture version %u", m.version);
                return CAP_ERR_BAD_VERSION;
            }
            seen_meta = 1;
            if (cb && cb->on_meta && cb->on_meta(ctx, &m) != 0) return CAP_ERR_CALLBACK_ABORT;
            continue;
        }

        switch (h.type) {
        case CAP_MEM: {
            uint64_t a[2];
            cr = read_exact(r, a, sizeof a);
            if (cr != CAP_OK) return cr;
            if (a[1] != r->rec_left) {
                set_err(r, "CAP_MEM length mismatch (%llu vs %llu)",
                        (unsigned long long)a[1], (unsigned long long)r->rec_left);
                return CAP_ERR_BAD_RECORD;
            }
            if (cb && cb->on_mem) {
                cr = ensure_scratch(r, a[1]);
                if (cr != CAP_OK) return cr;
                cr = read_exact(r, r->scratch, a[1]);
                if (cr != CAP_OK) return cr;
                if (cb->on_mem(ctx, a[0], r->scratch, a[1]) != 0) return CAP_ERR_CALLBACK_ABORT;
            }
            break;
        }
        case CAP_ZERO: {
            uint64_t a[2];
            if (h.size != sizeof a) { set_err(r, "bad CAP_ZERO size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, a, sizeof a);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_zero && cb->on_zero(ctx, a[0], a[1]) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        case CAP_POOL_INIT:
        case CAP_POOL_FINI:
        case CAP_PROGREL: {
            uint64_t a = 0;
            if (h.size != sizeof a) { set_err(r, "bad ptr record size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, &a, sizeof a);
            if (cr != CAP_OK) return cr;
            int rc = 0;
            if (h.type == CAP_POOL_INIT && cb && cb->on_pool_init) rc = cb->on_pool_init(ctx, a);
            if (h.type == CAP_POOL_FINI && cb && cb->on_pool_fini) rc = cb->on_pool_fini(ctx, a);
            if (h.type == CAP_PROGREL   && cb && cb->on_progrel)   rc = cb->on_progrel(ctx, a);
            if (rc != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        case CAP_MAPV: {
            uint64_t a[2];
            cr = read_exact(r, a, sizeof a);
            if (cr != CAP_OK) return cr;
            if (a[1] > r->rec_left / sizeof(CapMappingReq) || a[1] * sizeof(CapMappingReq) != r->rec_left) {
                set_err(r, "CAP_MAPV length mismatch");
                return CAP_ERR_BAD_RECORD;
            }
            uint64_t bytes = a[1] * sizeof(CapMappingReq);
            if (cb && cb->on_mapv) {
                cr = ensure_scratch(r, bytes);
                if (cr != CAP_OK) return cr;
                cr = read_exact(r, r->scratch, bytes);
                if (cr != CAP_OK) return cr;
                if (cb->on_mapv(ctx, a[0], (const CapMappingReq *)(const void *)r->scratch, a[1]) != 0)
                    return CAP_ERR_CALLBACK_ABORT;
            }
            break;
        }
        case CAP_TEXREG: {
            CapTexReg reg;
            if (h.size != sizeof reg) { set_err(r, "bad CAP_TEXREG size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, &reg, sizeof reg);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_texreg && cb->on_texreg(ctx, &reg) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        case CAP_SAMPREG: {
            int32_t id = 0;
            PdirectNvn2SampPar sp;
            if (h.size != sizeof id + sizeof sp) { set_err(r, "bad CAP_SAMPREG size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, &id, sizeof id);
            if (cr != CAP_OK) return cr;
            cr = read_exact(r, &sp, sizeof sp);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_sampreg && cb->on_sampreg(ctx, id, &sp) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        case CAP_TEXREL: {
            PdirectNvn2Tex t;
            if (h.size != sizeof t) { set_err(r, "bad CAP_TEXREL size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, &t, sizeof t);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_texrel && cb->on_texrel(ctx, &t) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        case CAP_SUBMIT:
            cr = handle_submit(r, cb, ctx);
            if (cr != CAP_OK) return cr;
            break;
        case CAP_PRESENT: {
            CapPresent pres;
            if (h.size != sizeof pres) { set_err(r, "bad CAP_PRESENT size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, &pres, sizeof pres);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_present && cb->on_present(ctx, &pres) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        case CAP_WTEX: {
            CapWtex w;
            cr = read_exact(r, &w, sizeof w);
            if (cr != CAP_OK) return cr;
            if (w.bytes != r->rec_left) {
                set_err(r, "CAP_WTEX length mismatch (%llu vs %llu)",
                        (unsigned long long)w.bytes, (unsigned long long)r->rec_left);
                return CAP_ERR_BAD_RECORD;
            }
            if (cb && cb->on_wtex) {
                if (r->opts.skip_bulk_payloads) {
                    if (cb->on_wtex(ctx, &w, NULL) != 0) return CAP_ERR_CALLBACK_ABORT;
                } else {
                    cr = ensure_scratch(r, w.bytes);
                    if (cr != CAP_OK) return cr;
                    cr = read_exact(r, r->scratch, w.bytes);
                    if (cr != CAP_OK) return cr;
                    if (cb->on_wtex(ctx, &w, r->scratch) != 0) return CAP_ERR_CALLBACK_ABORT;
                }
            }
            break;
        }
        case CAP_WIMG: {
            CapWimg w;
            cr = read_exact(r, &w, sizeof w);
            if (cr != CAP_OK) return cr;
            if (w.bytes != r->rec_left) {
                set_err(r, "CAP_WIMG length mismatch (%llu vs %llu)",
                        (unsigned long long)w.bytes, (unsigned long long)r->rec_left);
                return CAP_ERR_BAD_RECORD;
            }
            if (cb && cb->on_wimg) {
                if (r->opts.skip_bulk_payloads) {
                    if (cb->on_wimg(ctx, &w, NULL) != 0) return CAP_ERR_CALLBACK_ABORT;
                } else {
                    cr = ensure_scratch(r, w.bytes);
                    if (cr != CAP_OK) return cr;
                    cr = read_exact(r, r->scratch, w.bytes);
                    if (cr != CAP_OK) return cr;
                    if (cb->on_wimg(ctx, &w, r->scratch) != 0) return CAP_ERR_CALLBACK_ABORT;
                }
            }
            break;
        }
        case CAP_GWRITTEN: {
            uint64_t a[2];
            if (h.size != sizeof a) { set_err(r, "bad CAP_GWRITTEN size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, a, sizeof a);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_gwritten && cb->on_gwritten(ctx, a[0], a[1]) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        case CAP_GPUMEM: {
            uint64_t a[2];
            cr = read_exact(r, a, sizeof a);
            if (cr != CAP_OK) return cr;
            if (a[1] != r->rec_left) {
                set_err(r, "CAP_GPUMEM length mismatch");
                return CAP_ERR_BAD_RECORD;
            }
            if (cb && cb->on_gpumem) {
                if (r->opts.skip_bulk_payloads) {
                    if (cb->on_gpumem(ctx, a[0], NULL, a[1]) != 0) return CAP_ERR_CALLBACK_ABORT;
                } else {
                    cr = ensure_scratch(r, a[1]);
                    if (cr != CAP_OK) return cr;
                    cr = read_exact(r, r->scratch, a[1]);
                    if (cr != CAP_OK) return cr;
                    if (cb->on_gpumem(ctx, a[0], r->scratch, a[1]) != 0) return CAP_ERR_CALLBACK_ABORT;
                }
            }
            break;
        }
        case CAP_SPARSE: {
            uint64_t a[2];
            uint8_t key[64];
            cr = read_exact(r, a, sizeof a);
            if (cr != CAP_OK) return cr;
            if (a[0] > sizeof key || a[0] > r->rec_left || a[1] != r->rec_left - a[0]) {
                set_err(r, "CAP_SPARSE length mismatch");
                return CAP_ERR_BAD_RECORD;
            }
            cr = read_exact(r, key, a[0]);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_sparse) {
                if (r->opts.skip_bulk_payloads) {
                    if (cb->on_sparse(ctx, key, a[0], NULL, a[1]) != 0) return CAP_ERR_CALLBACK_ABORT;
                } else {
                    cr = ensure_scratch(r, a[1]);
                    if (cr != CAP_OK) return cr;
                    cr = read_exact(r, r->scratch, a[1]);
                    if (cr != CAP_OK) return cr;
                    if (cb->on_sparse(ctx, key, a[0], r->scratch, a[1]) != 0) return CAP_ERR_CALLBACK_ABORT;
                }
            }
            break;
        }
        case CAP_FINISH:
            if (h.size != 0) { set_err(r, "bad CAP_FINISH size"); return CAP_ERR_BAD_RECORD; }
            if (cb && cb->on_finish && cb->on_finish(ctx) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        case CAP_FRAME: {
            uint64_t frame = 0;
            if (h.size != sizeof frame) { set_err(r, "bad CAP_FRAME size"); return CAP_ERR_BAD_RECORD; }
            cr = read_exact(r, &frame, sizeof frame);
            if (cr != CAP_OK) return cr;
            if (cb && cb->on_frame && cb->on_frame(ctx, frame) != 0) return CAP_ERR_CALLBACK_ABORT;
            break;
        }
        default:
            set_err(r, "unknown record type %u", h.type);
            return CAP_ERR_BAD_RECORD;
        }
    }
}
