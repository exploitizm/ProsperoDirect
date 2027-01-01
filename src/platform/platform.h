// L0: all that touches the system. ps5.c implements it with the console's modules, host.c with a fake for tests.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "pdirect/pdirect.h"

enum { PLAT_FLIP_DWORDS = 64 };

int plat_open(char *err, size_t errn);                       // 1 on success, for all int functions here
void plat_close(void);
// Direct memory the CPU and the GPU share. low: inside the window 32-bit GPU pointers reach.
// size: a multiple of 2 MiB. phys names the memory to plat_unmap and plat_sparse_map, plus an offset. With bit 63 it is in several pieces,
// which only plat_unmap and plat_piece take; memory of exactly 2 MiB, or for the low heap, never is.
int plat_map(uint64_t size, int low, PdirectMem *out, uint64_t *phys);
extern uint32_t plat_split;                          // probes only: nothing whole, but pieces of at most so many bytes in descending order; 0: off
void plat_unmap(PdirectMem *m, uint64_t phys);
uint64_t plat_piece(uint64_t phys, uint64_t at);             // of such memory: where the 64 KiB at `at`, a multiple of that, are
// Addresses where nothing need be mapped: the GPU reads 0 there. Multiples of 64 KiB.
#define PLAT_SPARSE_BASE 0x8000000000ull
#define PLAT_SPARSE_BYTES (128ull << 30)
int plat_sparse_open(void);                                  // may be called again
int plat_sparse_map(uint64_t va, uint64_t size, uint64_t phys);
int plat_sparse_unmap(uint64_t va, uint64_t size);
int plat_gpu_forget(void);                                   // after either: the GPU looks up every address anew
int plat_submit(const PdirectMem *words, uint32_t dwords, char *err, size_t errn);
// Only the probe `acb` uses this. queue: 0x20 and up; 0x1f is reported to crash.
int plat_submit_compute(uint32_t queue, const PdirectMem *words, uint32_t dwords, char *err, size_t errn);
void plat_suspend_point(void);
void plat_flush_cpu(const void *p, size_t n);                // write back and drop cache lines
uint64_t plat_now_ns(void);
void plat_sleep_us(uint32_t us);
void plat_log(const char *line);

// Calls work(arg, i) for each i below count on a few threads, and returns when all are done.
void plat_parallel(void (*work)(void *arg, uint32_t i), void *arg, uint32_t count);
int plat_pump_start(void (*fn)(void *), void *arg);          // one helper thread that runs fn after each wake
void plat_pump_wake(void);                                   // merged while fn still runs
uint64_t plat_pump_submit_ns(void);                          // what the pump spent on submissions handed to it, since the last call
void plat_pump_stop(void);

int plat_display_open(uint32_t width, uint32_t height, const PdirectMem *buffers, int count, char *err, size_t errn);
void plat_display_close(void);
int plat_display_flip_packet(uint32_t *words, int buffer, int64_t arg);   // PLAT_FLIP_DWORDS words
int64_t plat_display_shown(void);                            // the arg of the newest flip that happened, or -1
int plat_page_units(int *cpu_used, int *gpu_used);
