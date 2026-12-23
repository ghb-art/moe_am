/* Diagnostic-only glibc heap tracker. Never preload in timed workloads.
 *
 * Tracks live malloc-family usable bytes without allocating metadata. The
 * static table is instrumentation memory, excluded from predictor inventory.
 * Direct mmap, static/private allocators and allocations bypassing these
 * symbols are explicitly outside coverage. A map overflow or unmatched free
 * makes an event unsuitable for a strict no-growth conclusion.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <malloc.h>
#include <pthread.h>
#include <stdint.h>
#include <stddef.h>

extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void __libc_free(void *);
extern void *__libc_memalign(size_t, size_t);

#define CAPACITY (1u << 20)
#define MASK (CAPACITY - 1u)
typedef struct { void *ptr; size_t bytes; } item;
static item table[CAPACITY];
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static size_t live_bytes, peak_bytes, entries;
static unsigned long long unknown_frees, overflow_events, realloc_upper_bounds;
static __thread int inside;

static size_t hash_ptr(void *p) {
    uintptr_t x=(uintptr_t)p >> 4;
    x ^= x >> 33; x *= UINT64_C(0xff51afd7ed558ccd);
    x ^= x >> 33; x *= UINT64_C(0xc4ceb9fe1a85ec53);
    x ^= x >> 33; return (size_t)x & MASK;
}

static void update_peak(size_t n) { if (n > peak_bytes) peak_bytes=n; }

static void add_locked(void *ptr, size_t n) {
    size_t pos=hash_ptr(ptr);
    for (size_t k=0;k<CAPACITY;k++,pos=(pos+1)&MASK) {
        if (!table[pos].ptr) {
            table[pos].ptr=ptr;table[pos].bytes=n;entries++;
            live_bytes+=n;update_peak(live_bytes);return;
        }
        if (table[pos].ptr==ptr) { overflow_events++; return; }
    }
    overflow_events++;
}

static size_t remove_locked(void *ptr) {
    size_t pos=hash_ptr(ptr);
    for (size_t k=0;k<CAPACITY;k++,pos=(pos+1)&MASK) {
        if (!table[pos].ptr) { unknown_frees++; return 0; }
        if (table[pos].ptr==ptr) {
            size_t n=table[pos].bytes;live_bytes-=n;entries--;
            size_t hole=pos, next=(pos+1)&MASK;
            while (table[next].ptr) {
                size_t origin=hash_ptr(table[next].ptr);
                if (((next-origin)&MASK) >= ((next-hole)&MASK)) {
                    table[hole]=table[next];hole=next;
                }
                next=(next+1)&MASK;
            }
            table[hole].ptr=NULL;table[hole].bytes=0;return n;
        }
    }
    unknown_frees++;return 0;
}

static void record_add(void *p) {
    if (!p || inside) return;
    inside=1;size_t n=malloc_usable_size(p);
    pthread_mutex_lock(&mutex);add_locked(p,n);pthread_mutex_unlock(&mutex);inside=0;
}
static void record_remove(void *p) {
    if (!p || inside) return;
    inside=1;pthread_mutex_lock(&mutex);remove_locked(p);pthread_mutex_unlock(&mutex);inside=0;
}

void *malloc(size_t n) { void *p=__libc_malloc(n);record_add(p);return p; }
void *calloc(size_t n,size_t size) { void *p=__libc_calloc(n,size);record_add(p);return p; }
void free(void *p) { if (!p) return;record_remove(p);__libc_free(p); }
void *memalign(size_t alignment,size_t size) {
    void *p=__libc_memalign(alignment,size);record_add(p);return p;
}
void *aligned_alloc(size_t alignment,size_t size) {
    void *p=__libc_memalign(alignment,size);record_add(p);return p;
}
int posix_memalign(void **out,size_t alignment,size_t size) {
    if (alignment<sizeof(void*) || alignment%sizeof(void*) || (alignment&(alignment-1))) return EINVAL;
    void *p=__libc_memalign(alignment,size);if (!p) return ENOMEM;
    record_add(p);*out=p;return 0;
}
void *realloc(void *p,size_t n) {
    if (!p) { void *q=__libc_realloc(NULL,n);record_add(q);return q; }
    if (inside) return __libc_realloc(p,n);
    inside=1;pthread_mutex_lock(&mutex);
    size_t before=live_bytes,old=remove_locked(p);
    pthread_mutex_unlock(&mutex);
    void *q=__libc_realloc(p,n);
    pthread_mutex_lock(&mutex);
    if (q) {
        size_t size=malloc_usable_size(q);add_locked(q,size);
        if (q!=p && old) { update_peak(before+size);realloc_upper_bounds++; }
    } else if (n) {
        /* Failed realloc leaves the original allocation alive. */
        if (old) add_locked(p,old);
    }
    pthread_mutex_unlock(&mutex);inside=0;return q;
}

void noextra_heap_reset_peak(void) {
    pthread_mutex_lock(&mutex);peak_bytes=live_bytes;pthread_mutex_unlock(&mutex);
}
size_t noextra_heap_live_bytes(void) {
    pthread_mutex_lock(&mutex);size_t n=live_bytes;pthread_mutex_unlock(&mutex);return n;
}
size_t noextra_heap_peak_bytes(void) {
    pthread_mutex_lock(&mutex);size_t n=peak_bytes;pthread_mutex_unlock(&mutex);return n;
}
size_t noextra_heap_entries(void) {
    pthread_mutex_lock(&mutex);size_t n=entries;pthread_mutex_unlock(&mutex);return n;
}
unsigned long long noextra_heap_unknown_frees(void) {
    pthread_mutex_lock(&mutex);unsigned long long n=unknown_frees;pthread_mutex_unlock(&mutex);return n;
}
unsigned long long noextra_heap_overflow_events(void) {
    pthread_mutex_lock(&mutex);unsigned long long n=overflow_events;pthread_mutex_unlock(&mutex);return n;
}
unsigned long long noextra_heap_realloc_upper_bounds(void) {
    pthread_mutex_lock(&mutex);unsigned long long n=realloc_upper_bounds;pthread_mutex_unlock(&mutex);return n;
}
size_t noextra_heap_instrumentation_bytes(void) { return sizeof(table); }
