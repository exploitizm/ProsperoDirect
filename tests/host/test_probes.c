// The console's probe program on the software GPU: its steps must work before a console sees them.
#include <stdio.h>
#include <string.h>

#include "../../include/pdirect/pdirect.h"
#include "../../probes/probes.h"
#include "../../src/platform/host.h"

static const char *folder;
static int save(const char *name, const void *p, size_t n) {
    char path[500];
    snprintf(path, sizeof path, "%s/%s", folder, name);
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t k = fwrite(p, 1, n, f);
    return !fclose(f) && k == n;
}
static int load(const char *name, void *p, size_t cap) {
    char path[500];
    snprintf(path, sizeof path, "%s/%s", folder, name);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t k = fread(p, 1, cap, f);
    return fclose(f) ? -1 : (int)k;
}
// test_probes            run the steps
// test_probes -c DIR     the compute tests of DIR/compute.bin, without running them: everything but the GPU's work
// test_probes -m DIR     the steps of probes/mesh.c with DIR/mesh.bin, likewise
// test_probes -r STEPS   run these steps, at a small size
// test_probes DIR        save the pictures of `image` at the console's size, to compare with the console's
int main(int argc, char **argv) {
    ProbeSetup s = {.width = 320, .height = 180, .flags = PDIRECT_CHECK, .no_gpu = 1};
    if (argc == 3 && !strcmp(argv[1], "-r")) return probes_run(argv[2], &s) != 0;
    if (argc == 3 && !strcmp(argv[1], "-c")) return folder = argv[2], s.load = load, host_gpu.skip_draws = 1, probes_run("compute hazards vfetch culling", &s) != 0;
    if (argc == 3 && !strcmp(argv[1], "-m")) return folder = argv[2], s.load = load, host_gpu.skip_draws = 1, probes_run("indirect indirect:2 multi mesh mesh:2 mesh:3 mesh:4 mesh:5 mesh:6 mesh:7 mesh:8 mesh:9 mesh:10 mesh:11 mesh:12 mesh:13 mesh:605 mesh:64 tasks tasks:64 acb:1 acb:2", &s) != 0;
    if (argc == 2) {
        folder = argv[1];
        return probes_run("image", &(ProbeSetup){1920, 1080, PDIRECT_CHECK, save, load, .no_gpu = 1});
    }
    int bad = probes_run("hello submit stamps data nops windows clear:1 triangle:1 backends gears:1 image counter:1", &s);
    bad += probes_run("suspend:1", &s) + probes_run("suspend:2", &s) + probes_run("commands", &s) + probes_run("suspend", &s);
    bad += probes_run("nonsense", &s) != 1;
    return bad ? fprintf(stderr, "%d failed\n", bad), 1 : 0;
}
