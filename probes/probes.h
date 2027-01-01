// The probes and the longer runs, as named steps: "submit stamps gears:600".
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct {
    uint32_t width, height, flags;
    int (*save)(const char *name, const void *p, size_t n);   // where `image` puts its pictures, or NULL
    int (*load)(const char *name, void *p, size_t cap);       // the same folder: bytes read, or -1
    int (*open)(const char *name);                            // a file there that is too large to load; -1: not there
    int64_t (*read)(int file, void *p, uint64_t n);
    void (*close)(int file);
    int no_gpu;                     // the PC: compute dispatches do nothing
} ProbeSetup;
int probes_run(const char *steps, const ProbeSetup *setup);   // the number of steps that failed
