/* LD_PRELOAD interposer for CUDA driver-API device allocations.
 *
 * Tracks net outstanding bytes allocated through cuMemAlloc_v2 /
 * cuMemAllocPitch_v2 and freed through cuMemFree_v2, reporting once a
 * second to stderr. Only calls that resolve through the dynamic linker are
 * seen (pycuda's direct driver-API calls); CUDA libraries that obtain
 * entry points via cuGetProcAddress (cuFFT internals on CUDA 12) bypass
 * this -- which is exactly the discrimination we want.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int CUresult;
typedef unsigned long long CUdeviceptr;

#define TABLE_SIZE 65536
static struct { CUdeviceptr ptr; size_t size; } table[TABLE_SIZE];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static long long net_bytes = 0;
static long long peak_bytes = 0;
static long long n_alloc = 0, n_free = 0;
static time_t last_report = 0;

static void note_alloc(CUdeviceptr p, size_t n)
{
    pthread_mutex_lock(&lock);
    unsigned h = (unsigned)((p >> 8) % TABLE_SIZE);
    for (unsigned i = 0; i < TABLE_SIZE; i++) {
        unsigned j = (h + i) % TABLE_SIZE;
        if (table[j].ptr == 0) {
            table[j].ptr = p;
            table[j].size = n;
            break;
        }
    }
    net_bytes += (long long)n;
    n_alloc++;
    if (net_bytes > peak_bytes) peak_bytes = net_bytes;
    time_t now = time(NULL);
    if (now != last_report) {
        last_report = now;
        fprintf(stderr, "CUMEM_SPY net=%.1f MB peak=%.1f MB allocs=%lld frees=%lld\n",
                net_bytes / 1048576.0, peak_bytes / 1048576.0, n_alloc, n_free);
    }
    pthread_mutex_unlock(&lock);
}

static void note_free(CUdeviceptr p)
{
    if (!p) return;
    pthread_mutex_lock(&lock);
    unsigned h = (unsigned)((p >> 8) % TABLE_SIZE);
    for (unsigned i = 0; i < TABLE_SIZE; i++) {
        unsigned j = (h + i) % TABLE_SIZE;
        if (table[j].ptr == p) {
            net_bytes -= (long long)table[j].size;
            table[j].ptr = 0;
            table[j].size = 0;
            break;
        }
    }
    n_free++;
    pthread_mutex_unlock(&lock);
}

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize)
{
    static CUresult (*real)(CUdeviceptr *, size_t) = NULL;
    if (!real) real = dlsym(RTLD_NEXT, "cuMemAlloc_v2");
    CUresult r = real(dptr, bytesize);
    if (r == 0) note_alloc(*dptr, bytesize);
    return r;
}

CUresult cuMemFree_v2(CUdeviceptr dptr)
{
    static CUresult (*real)(CUdeviceptr) = NULL;
    if (!real) real = dlsym(RTLD_NEXT, "cuMemFree_v2");
    CUresult r = real(dptr);
    if (r == 0) note_free(dptr);
    return r;
}
