// The console program: runs the steps named in /data/pagc/steps.txt and logs to /data/pagc/log.txt and the system log.
#include <stdio.h>

#include "../src/platform/ps5.h"
#include "probes.h"

static int save(const char *name, const void *p, size_t n) {
    char path[100];
    snprintf(path, sizeof path, "/data/pagc/%s", name);
    return plat_write_file(path, p, n);
}
static int load(const char *name, void *p, size_t cap) {
    char path[100];
    snprintf(path, sizeof path, "/data/pagc/%s", name);
    return plat_read_file(path, p, cap);
}
static int open_file(const char *name) {
    char path[100];
    snprintf(path, sizeof path, "/data/pagc/%s", name);
    return plat_file_open(path);
}
int title_main(void) {
    char steps[512];
    int log = plat_log_open("/data/pagc", "log.txt");
    if (!log) log = plat_log_open("/app0", "log.txt");
    plat_log("pdirect: title started");
    char size[80];
    snprintf(size, sizeof size, "direct memory: %llu MiB", (unsigned long long)(plat_direct_memory() >> 20));
    plat_log(size);
    if (plat_read_file("/data/pagc/steps.txt", steps, sizeof steps) <= 0 && plat_read_file("/app0/steps.txt", steps, sizeof steps) <= 0)
        __builtin_memcpy(steps, "hello", 6);
    plat_log(steps);
    int failed = probes_run(steps, &(ProbeSetup){1920, 1080, PDIRECT_CHECK, save, load, open_file, plat_file_read, plat_file_close, 0});
    // The console reports a title that ends by itself as crashed, so tools/ps5_console.py asks this one to stay and closes it.
    for (int s = 0; s < 120 && plat_read_file("/data/pagc/stay.txt", steps, sizeof steps) >= 0; s++) plat_sleep_us(1000000);
    return failed;
}
