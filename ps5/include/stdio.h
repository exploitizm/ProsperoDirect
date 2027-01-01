#pragma once
#include <stdarg.h>
#include <stddef.h>
typedef struct FILE FILE;   // for pm4_dump, which the linker drops from a title: nothing here implements these three
int fprintf(FILE *, const char *, ...);
int fputs(const char *, FILE *);
int fputc(int, FILE *);
int snprintf(char *, size_t, const char *, ...) __attribute__((format(printf, 3, 4)));
int vsnprintf(char *, size_t, const char *, va_list);
