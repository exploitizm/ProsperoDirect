#pragma once
#include <stdint.h>
typedef int clockid_t;
enum { CLOCK_MONOTONIC = 4 };
struct timespec { int64_t tv_sec; int64_t tv_nsec; };
int clock_gettime(clockid_t, struct timespec *);
