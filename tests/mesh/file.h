// mesh.bin: compiled shaders by name. tests/mesh/gen.py writes it.
#pragma once
#include <stdint.h>
#include <string.h>
enum { MESH_MAGIC = 0x4d434750, MESH_NAMES = 32 };
typedef struct { uint32_t magic, bytes, count, reserved; struct { char name[24]; uint32_t at, bytes; } file[MESH_NAMES]; } MeshFile;
static inline const void *mesh_file(const void *all, size_t size, const char *name, size_t *bytes) {   // NULL if damaged or without it
    const MeshFile *h = all;
    if (size < sizeof *h || h->magic != MESH_MAGIC || h->bytes != size || h->count > MESH_NAMES) return NULL;
    for (uint32_t i = 0; i < h->count; i++)
        if (!strncmp(h->file[i].name, name, sizeof h->file[i].name) && h->file[i].at <= size && h->file[i].bytes <= size - h->file[i].at)
            return *bytes = h->file[i].bytes, (const uint8_t *)all + h->file[i].at;
    return NULL;
}
