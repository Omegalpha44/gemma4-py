#include "gemma4_internal.h"
#include <stdlib.h>
#include <stdio.h>

#if defined(_WIN32) || defined(_WIN64)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <intrin.h>
  #include <malloc.h>

void* g4_aligned_alloc(size_t alignment, size_t size) {
    if (size == 0) size = alignment;
    return _aligned_malloc(size, alignment);
}

void g4_aligned_free(void* ptr) {
    if (ptr) _aligned_free(ptr);
}

#define G4_SPIN_ITERS 32000

typedef struct g4_worker_arg {
    g4_pool* pool;
    int      tid;
} g4_worker_arg;

struct g4_pool {
    int            n_threads;
    int            n_workers;
    HANDLE*        threads;
    g4_worker_arg* args;

    /* Cache-line separated atomics to avoid false sharing */
    G4_ALIGN(64) volatile long gen;
    G4_ALIGN(64) volatile long remaining;
    G4_ALIGN(64) volatile long sleeping;
    G4_ALIGN(64) volatile long stop;

    g4_task_fn     fn;
    void*          arg;

    SRWLOCK            lock;
    CONDITION_VARIABLE cv;
};

static DWORD WINAPI g4_worker_main(LPVOID param) {
    g4_worker_arg* warg = (g4_worker_arg*)param;
    g4_pool* pool = warg->pool;
    const int tid = warg->tid;
    const int n_threads = pool->n_threads;
    long last_gen = 0;

    for (;;) {
        long cur_gen = InterlockedCompareExchange(&pool->gen, 0, 0);
        if (cur_gen == last_gen) {
            int spin = 0;
            while (spin < G4_SPIN_ITERS) {
                cur_gen = *(volatile long*)&pool->gen;
                if (cur_gen != last_gen) break;
                _mm_pause();
                spin++;
            }
            if (cur_gen == last_gen) {
                /* Dekker barrier: publish sleeping=1 BEFORE checking gen */
                InterlockedIncrement(&pool->sleeping);
                AcquireSRWLockExclusive(&pool->lock);
                while ((cur_gen = InterlockedCompareExchange(&pool->gen, 0, 0)) == last_gen) {
                    SleepConditionVariableSRW(&pool->cv, &pool->lock, INFINITE, 0);
                }
                ReleaseSRWLockExclusive(&pool->lock);
                InterlockedDecrement(&pool->sleeping);
            }
        }

        last_gen = cur_gen;
        if (InterlockedCompareExchange(&pool->stop, 0, 0)) {
            break;
        }

        g4_task_fn fn = pool->fn;
        void* arg = pool->arg;
        if (fn) {
            fn(tid, n_threads, arg);
        }

        InterlockedDecrement(&pool->remaining);
    }

    return 0;
}

g4_pool* g4_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 128) n_threads = 128;

    g4_pool* pool = (g4_pool*)g4_aligned_alloc(64, sizeof(g4_pool));
    if (!pool) return NULL;
    memset(pool, 0, sizeof(g4_pool));

    pool->n_threads = n_threads;
    pool->n_workers = n_threads - 1;
    InitializeSRWLock(&pool->lock);
    InitializeConditionVariable(&pool->cv);

    if (pool->n_workers > 0) {
        pool->threads = (HANDLE*)calloc((size_t)pool->n_workers, sizeof(HANDLE));
        pool->args    = (g4_worker_arg*)calloc((size_t)pool->n_workers, sizeof(g4_worker_arg));
        if (!pool->threads || !pool->args) {
            free(pool->threads);
            free(pool->args);
            g4_aligned_free(pool);
            return NULL;
        }
        for (int i = 0; i < pool->n_workers; ++i) {
            pool->args[i].pool = pool;
            pool->args[i].tid  = i + 1;
            pool->threads[i] = CreateThread(NULL, 0, g4_worker_main, &pool->args[i], 0, NULL);
            if (!pool->threads[i]) {
                /* Tear down already-created threads */
                InterlockedExchange(&pool->stop, 1);
                InterlockedIncrement(&pool->gen);
                WakeAllConditionVariable(&pool->cv);
                for (int j = 0; j < i; ++j) {
                    WaitForSingleObject(pool->threads[j], INFINITE);
                    CloseHandle(pool->threads[j]);
                }
                free(pool->threads);
                free(pool->args);
                g4_aligned_free(pool);
                return NULL;
            }
        }
    }

    return pool;
}

void g4_pool_destroy(g4_pool* pool) {
    if (!pool) return;
    if (pool->n_workers > 0) {
        InterlockedExchange(&pool->stop, 1);
        AcquireSRWLockExclusive(&pool->lock);
        InterlockedIncrement(&pool->gen);
        WakeAllConditionVariable(&pool->cv);
        ReleaseSRWLockExclusive(&pool->lock);

        for (int i = 0; i < pool->n_workers; ++i) {
            if (pool->threads[i]) {
                WaitForSingleObject(pool->threads[i], INFINITE);
                CloseHandle(pool->threads[i]);
            }
        }
        free(pool->threads);
        free(pool->args);
    }
    g4_aligned_free(pool);
}

void g4_pool_run(g4_pool* pool, g4_task_fn fn, void* arg) {
    if (!pool || pool->n_workers == 0) {
        fn(0, 1, arg);
        return;
    }

    pool->fn  = fn;
    pool->arg = arg;
    InterlockedExchange(&pool->remaining, pool->n_workers);

    /* Dekker barrier: publish gen FIRST (full fence), THEN check sleeping */
    InterlockedIncrement(&pool->gen);
    if (InterlockedCompareExchange(&pool->sleeping, 0, 0) > 0) {
        AcquireSRWLockExclusive(&pool->lock);
        WakeAllConditionVariable(&pool->cv);
        ReleaseSRWLockExclusive(&pool->lock);
    }

    /* Main thread executes slice 0 */
    fn(0, pool->n_threads, arg);

    /* Spin-wait for workers to complete */
    while (InterlockedCompareExchange(&pool->remaining, 0, 0) > 0) {
        _mm_pause();
    }
}

int g4_pool_num_threads(const g4_pool* pool) {
    return pool ? pool->n_threads : 1;
}

#else /* POSIX (Linux / macOS) */

  #include <pthread.h>
  #include <stdatomic.h>
  #include <sched.h>
  #if defined(__x86_64__) || defined(__i386__)
    #include <immintrin.h>
    #define G4_CPU_PAUSE() _mm_pause()
  #else
    #define G4_CPU_PAUSE() sched_yield()
  #endif

void* g4_aligned_alloc(size_t alignment, size_t size) {
    void* ptr = NULL;
    if (size == 0) size = alignment;
    if (posix_memalign(&ptr, alignment, size) != 0) return NULL;
    return ptr;
}

void g4_aligned_free(void* ptr) {
    free(ptr);
}

#define G4_SPIN_ITERS 32000

typedef struct g4_worker_arg {
    g4_pool* pool;
    int      tid;
} g4_worker_arg;

struct g4_pool {
    int            n_threads;
    int            n_workers;
    pthread_t*     threads;
    g4_worker_arg* args;

    G4_ALIGN(64) atomic_int gen;
    G4_ALIGN(64) atomic_int remaining;
    G4_ALIGN(64) atomic_int sleeping;
    G4_ALIGN(64) atomic_int stop;

    g4_task_fn     fn;
    void*          arg;

    pthread_mutex_t mtx;
    pthread_cond_t  cv;
};

static void* g4_worker_main(void* param) {
    g4_worker_arg* warg = (g4_worker_arg*)param;
    g4_pool* pool = warg->pool;
    const int tid = warg->tid;
    const int n_threads = pool->n_threads;
    int last_gen = 0;

    for (;;) {
        int cur_gen = atomic_load_explicit(&pool->gen, memory_order_acquire);
        if (cur_gen == last_gen) {
            int spin = 0;
            while (spin < G4_SPIN_ITERS) {
                cur_gen = atomic_load_explicit(&pool->gen, memory_order_acquire);
                if (cur_gen != last_gen) break;
                G4_CPU_PAUSE();
                spin++;
            }
            if (cur_gen == last_gen) {
                /* Dekker barrier: seq_cst publish sleeping BEFORE checking gen */
                atomic_fetch_add_explicit(&pool->sleeping, 1, memory_order_seq_cst);
                pthread_mutex_lock(&pool->mtx);
                while ((cur_gen = atomic_load_explicit(&pool->gen, memory_order_seq_cst)) == last_gen) {
                    pthread_cond_wait(&pool->cv, &pool->mtx);
                }
                pthread_mutex_unlock(&pool->mtx);
                atomic_fetch_sub_explicit(&pool->sleeping, 1, memory_order_seq_cst);
            }
        }

        last_gen = cur_gen;
        if (atomic_load_explicit(&pool->stop, memory_order_acquire)) {
            break;
        }

        g4_task_fn fn = pool->fn;
        void* arg = pool->arg;
        if (fn) {
            fn(tid, n_threads, arg);
        }

        atomic_fetch_sub_explicit(&pool->remaining, 1, memory_order_release);
    }

    return NULL;
}

g4_pool* g4_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 128) n_threads = 128;

    g4_pool* pool = (g4_pool*)g4_aligned_alloc(64, sizeof(g4_pool));
    if (!pool) return NULL;
    memset(pool, 0, sizeof(g4_pool));

    pool->n_threads = n_threads;
    pool->n_workers = n_threads - 1;
    atomic_init(&pool->gen, 0);
    atomic_init(&pool->remaining, 0);
    atomic_init(&pool->sleeping, 0);
    atomic_init(&pool->stop, 0);
    pthread_mutex_init(&pool->mtx, NULL);
    pthread_cond_init(&pool->cv, NULL);

    if (pool->n_workers > 0) {
        pool->threads = (pthread_t*)calloc((size_t)pool->n_workers, sizeof(pthread_t));
        pool->args    = (g4_worker_arg*)calloc((size_t)pool->n_workers, sizeof(g4_worker_arg));
        if (!pool->threads || !pool->args) {
            free(pool->threads);
            free(pool->args);
            g4_aligned_free(pool);
            return NULL;
        }
        for (int i = 0; i < pool->n_workers; ++i) {
            pool->args[i].pool = pool;
            pool->args[i].tid  = i + 1;
            pthread_create(&pool->threads[i], NULL, g4_worker_main, &pool->args[i]);
        }
    }
    return pool;
}

void g4_pool_destroy(g4_pool* pool) {
    if (!pool) return;
    if (pool->n_workers > 0) {
        atomic_store_explicit(&pool->stop, 1, memory_order_release);
        pthread_mutex_lock(&pool->mtx);
        atomic_fetch_add_explicit(&pool->gen, 1, memory_order_release);
        pthread_cond_broadcast(&pool->cv);
        pthread_mutex_unlock(&pool->mtx);
        for (int i = 0; i < pool->n_workers; ++i) {
            pthread_join(pool->threads[i], NULL);
        }
        free(pool->threads);
        free(pool->args);
    }
    pthread_mutex_destroy(&pool->mtx);
    pthread_cond_destroy(&pool->cv);
    g4_aligned_free(pool);
}

void g4_pool_run(g4_pool* pool, g4_task_fn fn, void* arg) {
    if (!pool || pool->n_workers == 0) {
        fn(0, 1, arg);
        return;
    }

    pool->fn  = fn;
    pool->arg = arg;
    atomic_store_explicit(&pool->remaining, pool->n_workers, memory_order_release);

    /* Dekker barrier: seq_cst publish gen FIRST, THEN check sleeping */
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&pool->mtx);
        pthread_cond_broadcast(&pool->cv);
        pthread_mutex_unlock(&pool->mtx);
    }

    fn(0, pool->n_threads, arg);

    while (atomic_load_explicit(&pool->remaining, memory_order_acquire) > 0) {
        G4_CPU_PAUSE();
    }
}

int g4_pool_num_threads(const g4_pool* pool) {
    return pool ? pool->n_threads : 1;
}

#endif
