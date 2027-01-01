// What a title may use beyond platform.h.
#pragma once
#include "platform.h"

int plat_log_open(const char *folder, const char *name);
int plat_read_file(const char *path, char *out, size_t cap);   // bytes read, or -1
int plat_file_open(const char *path);                           // -1: not there
int64_t plat_file_read(int fd, void *p, uint64_t n);           // fewer only at the end
void plat_file_close(int fd);
int plat_write_file(const char *path, const void *p, size_t n);
uint64_t plat_direct_memory(void);
int plat_agc_init(int form, uint32_t *code);
