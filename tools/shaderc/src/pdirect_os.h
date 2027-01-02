// What pdirect-cc needs from the system beyond C: threads with a large stack, the memory it holds, and a word when it crashes.
#pragma once
#include <malloc.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static const char *(*os_what_runs)(void);              // names the shader the calling thread compiles, or NULL

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>

typedef HANDLE OsThread;
static DWORD WINAPI os_thread_main(void *run) { return ((void (*)(void))run)(), 0; }
static bool os_thread_start(OsThread *t, void (*run)(void), size_t stack) {
    return (*t = CreateThread(NULL, stack, os_thread_main, (void *)run, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL)) != NULL;
}
static void os_thread_join(OsThread t) { WaitForSingleObject(t, INFINITE), CloseHandle(t); }
static void os_sleep_ms(uint32_t ms) { Sleep(ms); }
static void os_trim(void) { _heapmin(); }
static uint32_t os_resident_mib(void) {                // what it has asked for, as Windows may have paged some of it out
    PROCESS_MEMORY_COUNTERS m = {.cb = sizeof m};
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m) ? (uint32_t)(m.PagefileUsage >> 20) : 0;
}
static LONG WINAPI os_crashed(EXCEPTION_POINTERS *e) {
    const char *in = os_what_runs();
    fprintf(stderr, "pdirect-cc: exception %#lx in %s\n", e->ExceptionRecord->ExceptionCode, in ? in : "set-up");
    fflush(stderr);
    TerminateProcess(GetCurrentProcess(), 3);
    return EXCEPTION_EXECUTE_HANDLER;
}
static void os_aborted(int sig) {
    const char *in = os_what_runs();
    fprintf(stderr, "pdirect-cc: signal %d in %s\n", sig, in ? in : "set-up");
    fflush(stderr);
    TerminateProcess(GetCurrentProcess(), 3);
}
static void os_report_crashes(const char *(*what)(void)) {
    os_what_runs = what;
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);      // no dialog that waits for a click
    SetUnhandledExceptionFilter(os_crashed);
    signal(SIGABRT, os_aborted);
}
#else
#include <pthread.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <execinfo.h>
#endif

typedef pthread_t OsThread;
static void *os_thread_main(void *run) { return ((void (*)(void))run)(), NULL; }
static bool os_thread_start(OsThread *t, void (*run)(void), size_t stack) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack);
    const bool ok = !pthread_create(t, &attr, os_thread_main, (void *)run);
    pthread_attr_destroy(&attr);
    return ok;
}
static void os_thread_join(OsThread t) { pthread_join(t, NULL); }
static void os_sleep_ms(uint32_t ms) { usleep(ms * 1000); }
static void os_trim(void) {
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}
static uint32_t os_resident_mib(void) {
    unsigned long total = 0, resident = 0;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        if (fscanf(f, "%lu %lu", &total, &resident) != 2) resident = 0;
        fclose(f);
    }
    return resident * (sysconf(_SC_PAGESIZE) / 1024) / 1024;
}
static void os_crashed(int sig) {
    const char *in = os_what_runs();
    dprintf(2, "pdirect-cc: signal %d in %s\n", sig, in ? in : "set-up");
#ifdef __GLIBC__
    void *frames[24];
    backtrace_symbols_fd(frames, backtrace(frames, 24), 2);
#endif
    _exit(3);
}
static void os_report_crashes(const char *(*what)(void)) {
    os_what_runs = what;
    const int all[] = {SIGSEGV, SIGABRT, SIGFPE, SIGILL, SIGBUS};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) signal(all[i], os_crashed);
}
#endif
