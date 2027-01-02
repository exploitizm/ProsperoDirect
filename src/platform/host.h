// What tests can see and do on the fake console.
#pragma once
#include <stdint.h>

#include "host_gpu.h"

typedef struct {
    int hang;                        // the "GPU" stops finishing work: fences never signal
    uint32_t submits, suspends;
    uint64_t flushed;                // bytes flushed from the CPU cache
    uint32_t last_words;             // dwords of the last submission
    uint32_t draws;
    int skip_draws;                  // compiled shaders, which the software GPU cannot run
    HostDraw draw;                   // totals
    int stream_fd;                   // when > 0, every submission's words are appended here
    uint64_t rbplus_draws, texels;                         // that put out two quads at once
} HostGpu;
extern HostGpu host_gpu;
void *host_cpu(uint64_t gpu, uint64_t size);   // NULL if that range is not mapped
int host_map_at(void *cpu, uint64_t gpu, uint64_t size);   // makes memory mapped elsewhere visible to the software GPU
void host_unmap_at(uint64_t gpu);
void *host_shader(uint64_t gpu, uint64_t size);            // the same through a shader: missing sparse pages are 0, and it may remember old ones
// For a stand-in kernel (tests/host/run_title.c)
extern uint32_t host_refuse, host_refused;                  // 1: plat_map finds no memory; how often it was asked since
uint64_t host_phys_take(uint64_t size);                    // multiples of 2 MiB; 0 if there is none left
void host_phys_give(uint64_t phys, uint64_t size);
void *host_show(void *at, uint64_t phys, uint64_t size);   // makes that memory visible, at any address if at is NULL
void host_sparse_at(void *cpu);
void host_sparse_mark(uint64_t va, uint64_t size, int there, uint64_t phys);
