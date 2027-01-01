// The PM4 walker and checker: every rule once, then random damage under ASan/UBSan.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/pm4/pm4.h"
#include "../../src/pm4/regs.h"

static int checks;
#define CHECK(c, ...) do { checks++; if (!(c)) { fprintf(stderr, "%s:%d: %s: ", __FILE__, __LINE__, #c); \
        fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } } while (0)

static int heap(void *ctx, uint64_t at, uint64_t size) { (void)ctx; return at >= 0x1000 && at <= 0x9000 && size <= 0x9000 - at; }
static void expect(const char *why, const uint32_t *w, uint32_t n) {   // why = NULL: accepted
    char err[200] = "";
    int ok = pm4_check(w, n, heap, NULL, err, sizeof err);
    CHECK(ok == !why && (!why || strstr(err, why)), "expected \"%s\", got \"%s\"", why ? why : "accepted", err);
}
#define T(why, ...) do { const uint32_t w_[] = {__VA_ARGS__}; expect(why, w_, sizeof w_ / 4); } while (0)
#define CC PKT3(PKT_CONTEXT_CONTROL, 2), 0x80000000, 0x80000000

int main(int argc, char **argv) {
    T(NULL, PKT_NOP1, 0x80000000, PKT3(PKT_NOP, 2), 1, 2);
    T("no packet", 0x12345678);
    T("runs past the end", PKT3(PKT_NOP, 3), 1, 2);
    T("never emits", PKT3(0x1f, 3), 1, 2, 3);
    T("froze", PKT3(PKT_INDIRECT_BUFFER, 3), 0x1000, 0, 4);
    T("with 4 dwords", PKT3(PKT_CONTEXT_CONTROL, 3), 1, 2, 3);
    T("before the preamble", PKT3(PKT_DRAW_INDEX_AUTO, 2), 3, 2);
    T(NULL, CC, PKT3(PKT_DRAW_INDEX_AUTO, 2), 3, 2);
    T(NULL, CC, PKT3(PKT_DRAW_INDEX_2, 5), 6, 0x1000, 0, 6, 0);
    T("not mapped", CC, PKT3(PKT_DRAW_INDEX_2, 5), 0x7000, 0x1000, 0, 6, 0);
    T("not aligned", CC, PKT3(PKT_DRAW_INDEX_2, 5), 6, 0x1001, 0, 6, 0);
    T(NULL, PKT3(PKT_SET_CONTEXT_REG, 2), CX_CB_TARGET_MASK, 15);
    T("no register", PKT3(PKT_SET_CONTEXT_REG, 2), 0x3ff, 15);
    T("no register", PKT3(PKT_SET_SH_REG, 3), SH_SPI_SHADER_USER_DATA_PS_31, 0, 0);
    T(NULL, PKT3(PKT_WRITE_DATA, 4), 0x500, 0x1000, 0, 7);
    T("not mapped", PKT3(PKT_WRITE_DATA, 4), 0x500, 0x9000, 0, 7);
    T("destination 4", PKT3(PKT_WRITE_DATA, 4), 0x400, 0x1000, 0, 7);
    T("source 0", PKT3(PKT_COPY_DATA, 5), 0x500, 0x1000, 0, 0x1000, 0);
    T(NULL, PKT3(PKT_COPY_DATA, 5), 1, 0x1000, 0, 0x2c00 + SH_COMPUTE_USER_DATA_0 + 3, 0);
    T("to register", PKT3(PKT_COPY_DATA, 5), 1, 0x1000, 0, 0x2c00 + SH_COMPUTE_PGM_RSRC1, 0);
    T("not mapped", PKT3(PKT_COPY_DATA, 5), 1, 0x9000, 0, 0x2c00 + SH_COMPUTE_USER_DATA_0, 0);
#define AT(a) PKT3(PKT_SET_BASE, 3), 1, a, 0
#define CS_AT(a) PKT3(PKT_SET_BASE, 3) | 2, 1, a, 0
    T(NULL, CC, AT(0x1000), PKT3(PKT_DRAW_INDIRECT, 4), 0, 0x8c, 0, 2);
    T("before the preamble", AT(0x1000), PKT3(PKT_DRAW_INDIRECT, 4), 0, 0x8c, 0, 2);
    T("no SET_BASE", CC, PKT3(PKT_DRAW_INDIRECT, 4), 0, 0x8c, 0, 2);
    T("no SET_BASE", CC, CS_AT(0x1000), PKT3(PKT_DRAW_INDIRECT, 4), 0, 0x8c, 0, 2);
    T("not mapped", CC, AT(0x8ff4), PKT3(PKT_DRAW_INDIRECT, 4), 0, 0x8c, 0, 2);
    T(NULL, CC, CS_AT(0x8ff4), PKT3(PKT_DISPATCH_INDIRECT, 2) | 2, 0, 0x2045);
    T("shader type", CC, CS_AT(0x8ff4), PKT3(PKT_DISPATCH_INDIRECT, 2), 0, 0x2045);
    T(NULL, CC, AT(0x1000), PKT3(PKT_DRAW_INDIRECT_MULTI, 9), 0, 0x8c, 0, 0, 0x800, 0, 0, 16, 2);
    T("not mapped", CC, AT(0x1000), PKT3(PKT_DRAW_INDIRECT_MULTI, 9), 0, 0x8c, 0, 0, 0x801, 0, 0, 16, 2);
    T("bytes apart", CC, AT(0x1000), PKT3(PKT_DRAW_INDIRECT_MULTI, 9), 0, 0x8c, 0, 0, 2, 0, 0, 12, 2);
    T("not mapped", CC, AT(0x1000), PKT3(PKT_DRAW_INDIRECT_MULTI, 9), 0, 0x8c, 0, 1u << 30, 2, 0x9000, 0, 16, 2);
    T("not mapped", CC, PKT3(PKT_INDEX_BASE, 2), 0x8000, 0, PKT3(PKT_INDEX_BUFFER_SIZE, 1), 0x801, AT(0x1000), PKT3(PKT_DRAW_INDEX_INDIRECT, 4), 0, 0x8c, 0, 0);
    T("waits on a register", PKT3(PKT_WAIT_REG_MEM, 6), 3, 0x1000, 0, 1, 1, 10);
    T("not aligned to 8", PKT3(PKT_RELEASE_MEM, 7), 0x528, 3u << 29, 0x1004, 0, 0, 0, 0);
    T(NULL, PKT3(PKT_RELEASE_MEM, 7), 0x528, 1u << 29, 0x1004, 0, 0, 0, 0);
    T("0 bytes", PKT3(PKT_DMA_DATA, 6), 2u << 29 | 3u << 20, 0, 0, 0x1000, 0, 0);
    T("not mapped", PKT3(PKT_DMA_DATA, 6), 2u << 29 | 3u << 20, 0, 0, 0x1000, 0, 0x8001);

    for (uint32_t n = 1; n < 40000; n += n < 40 ? 1 : 977) {       // a NOP header says its own length
        uint32_t *w = calloc(n, 4), at = 0;
        Pkt p;
        for (uint32_t left = n, *q = w; left;) {
            uint32_t k = left > 0x4000 ? 0x4000 : left;
            q[0] = k == 1 ? PKT_NOP1 : PKT3(PKT_NOP, k - 1);
            q += k, left -= k;
        }
        while (pm4_next(w, n, &at, &p) > 0) CHECK(p.op == PKT_NOP, "%u", p.op);
        CHECK(at == n, "%u of %u", at, n);
        free(w);
    }
    CHECK(!strcmp(pm4_reg_name(SPACE_CX, 0x2ab), "VGT_ESGS_RING_ITEMSIZE") && !pm4_reg_name(SPACE_CX, 0x3ff), "names");

    if (argc > 1) {                                                // damage a real stream
        static uint32_t w[8192], g[8192];
        FILE *f = fopen(argv[1], "rb"), *null = fopen("/dev/null", "w");
        CHECK(f && null, "%s", argv[1]);
        uint32_t n = (uint32_t)fread(g, 4, 8192, f), seed = 1, refused = 0;
        fclose(f);
        static Pm4State s;
        for (int i = 0; i < 20000; i++) {
            memcpy(w, g, n * 4);
            char err[200];
            for (int k = 0; k < 1 + i % 4; k++) seed = seed * 1664525 + 1013904223, w[(seed >> 8) % 1500] ^= 1u << (seed >> 27);
            uint32_t *exact = malloc(n * 4), at = 0;               // so that ASan sees a read past the end
            memcpy(exact, w, n * 4);
            refused += !pm4_check(exact, n, heap, NULL, err, sizeof err);
            Pkt p;
            while (pm4_next(exact, n, &at, &p) > 0) pm4_apply(&s, &p);
            if (i % 50 == 0) pm4_dump(null, exact, n);
            free(exact);
        }
        fclose(null);
        CHECK(refused > 1000, "%u", refused);
    }
    printf("%d checks\n", checks);
    return 0;
}
