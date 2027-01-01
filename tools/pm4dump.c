// pm4dump FILE [--state N]: decode a command stream. FILE holds raw little-endian dwords, or text with one hex dword a
// line (.hex). --state N prints the registers as draw N (from 0) sees them, sorted, so two streams can be diffed.
#include "../src/pm4/pm4.h"

#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 2 && !(argc == 4 && !strcmp(argv[2], "--state"))) return fprintf(stderr, "usage: pm4dump FILE [--state N]\n"), 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return perror(argv[1]), 1;
    uint32_t cap = 1u << 21, n = 0, *w = malloc(cap * 4ull);
    size_t l = strlen(argv[1]);
    if (l > 4 && !strcmp(argv[1] + l - 4, ".hex"))
        while (n < cap && fscanf(f, "%x", &w[n]) == 1) n++;
    else n = (uint32_t)fread(w, 4, cap, f);
    fclose(f);
    if (argc == 2) {
        pm4_dump(stdout, w, n);
    } else {
        static Pm4State s;
        uint32_t at = 0, want = (uint32_t)atoi(argv[3]);
        Pkt p;
        while (s.draws <= want && pm4_next(w, n, &at, &p) > 0) pm4_apply(&s, &p);
        for (uint32_t i = 0; i < 0x400; i++) if (s.cx_set[i]) pm4_dump_reg(stdout, SPACE_CX, i, s.cx[i]);
        for (uint32_t i = 0; i < 0x400; i++) if (s.sh_set[i]) pm4_dump_reg(stdout, SPACE_SH, i, s.sh[i]);
        for (uint32_t i = 0; i < 0x4000; i++) if (s.uc_set[i]) pm4_dump_reg(stdout, SPACE_UC, i, s.uc[i]);
        printf("draws %u\n", s.draws);
    }
    free(w);
    return 0;
}
