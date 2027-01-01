// The smallest whole program: opens the device, draws three gears and saves them as a picture.
//   build/host/first OUT.ppm        on a PC, where a software GPU runs the same commands the console gets
#include <stdio.h>
#include <stdlib.h>

#include "demo.h"

enum { WIDTH = 640, HEIGHT = 360 };

static int failed(const PdirectDevice *d, const char *what, PdirectResult r) {
    if (r) fprintf(stderr, "%s: %s %s\n", what, pdirect_result_name(r), d->error);
    return r != PDIRECT_OK;
}

int main(int argc, char **argv) {
    if (argc != 2) return fprintf(stderr, "usage: first OUT.ppm\n"), 2;
    static PdirectDevice d;
    static Demo demo;
    PdirectMem image;
    PdirectFence done;
    const PdirectConfig cfg = {.flags = PDIRECT_CHECK, .frames = 2, .frame_dwords = 1u << 16, .frame_table_bytes = 1u << 20,
                               .low_bytes = 16u << 20, .main_bytes = 256u << 20};
    if (failed(&d, "open", pdirect_open(&d, &cfg)) || failed(&d, "scene", demo_init(&demo, &d, WIDTH, HEIGHT))) return 1;
    if (failed(&d, "memory", pdirect_mem_alloc(&d, PDIRECT_HEAP_MAIN, demo.color_surface.bytes, demo.color_surface.align, &image))) return 1;

    // demo_frame (demo.c) shows the recording: a chunk, targets, a pipeline, tables, draws, and pdirect_submit
    if (failed(&d, "frame", demo_frame(&demo, &d, DEMO_GEARS, image.gpu, 1, 3, 0, &done, NULL))) return 1;
    if (failed(&d, "wait", pdirect_fence_wait(&d, done, 2000))) return 1;

    uint8_t *rows = malloc(WIDTH * HEIGHT * 4);
    FILE *f = fopen(argv[1], "wb");
    if (!rows || !f) return perror(argv[1]), 1;
    pdirect_surface_read(&demo.color_surface, 0, 0, 0, image.cpu, rows, WIDTH * 4);   // the image lies in the GPU's tiled order
    fprintf(f, "P6 %d %d 255\n", WIDTH, HEIGHT);
    for (int i = 0; i < WIDTH * HEIGHT; i++) fputc(rows[i * 4 + 2], f), fputc(rows[i * 4 + 1], f), fputc(rows[i * 4], f);   // BGRA to RGB
    free(rows);
    if (fclose(f)) return perror(argv[1]), 1;
    printf("%s: %u draws, %u command words checked\n", argv[1], (unsigned)d.stats.draws, (unsigned)d.stats.dwords);
    pdirect_close(&d);
    return 0;
}
