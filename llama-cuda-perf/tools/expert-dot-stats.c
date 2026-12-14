#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <dlfcn.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Each CPU expert split is synchronous. The flag lets every worker sample dots in that split.
static _Atomic bool in_expert_graph;
static _Thread_local uint32_t dot_position;

struct dot_time {
    _Atomic uint64_t calls;
    _Atomic uint64_t elapsed_ns;
};

static struct dot_time totals[4][2];
static const char * names[] = { "Q4_K", "Q5_K", "Q6_K", "IQ4_XS" };

static uint64_t now_ns(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC_RAW, &time);
    return (uint64_t)time.tv_sec*1000000000 + time.tv_nsec;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * graph) {
    typedef enum ggml_status (*compute_t)(ggml_backend_t, struct ggml_cgraph *);
    static compute_t compute;
    if (!compute) {
        compute = (compute_t)dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
        if (!compute) {
            abort();
        }
    }
    if (!ggml_backend_is_cpu(backend)) {
        return compute(backend, graph);
    }
    bool sample = false;
    for (int j = 0; j < ggml_graph_n_nodes(graph); ++j) {
        const struct ggml_tensor * node = ggml_graph_node(graph, j);
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[2]->view_src &&
                strncmp(node->src[2]->view_src->name, "moe_cache.cpu_ids-", sizeof("moe_cache.cpu_ids-") - 1) == 0) {
            sample = true;
            break;
        }
    }
    atomic_store_explicit(&in_expert_graph, sample, memory_order_relaxed);
    const enum ggml_status status = compute(backend, graph);
    atomic_store_explicit(&in_expert_graph, false, memory_order_relaxed);
    return status;
}

#define WRAP_DOT(function, kind) \
    void function(int n, float * output, size_t output_stride, const void * weights, size_t w_stride, \
                  const void * activation, size_t a_stride, int rows) { \
        typedef void (*dot_t)(int, float *, size_t, const void *, size_t, const void *, size_t, int); \
        static _Atomic(dot_t) dispatch; \
        dot_t dot = atomic_load_explicit(&dispatch, memory_order_relaxed); \
        if (!dot) { \
            dot = (dot_t)dlsym(RTLD_NEXT, #function); \
            if (!dot) { \
                abort(); \
            } \
            atomic_store_explicit(&dispatch, dot, memory_order_relaxed); \
        } \
        const bool sample = atomic_load_explicit(&in_expert_graph, memory_order_relaxed) && (++dot_position & 63) == 0; \
        const uint64_t start = sample ? now_ns() : 0; \
        dot(n, output, output_stride, weights, w_stride, activation, a_stride, rows); \
        if (sample) { \
            const uint64_t duration = now_ns() - start; \
            struct dot_time * total = &totals[kind][n <= 512 ? 0 : 1]; \
            atomic_fetch_add_explicit(&total->calls, 1, memory_order_relaxed); \
            atomic_fetch_add_explicit(&total->elapsed_ns, duration, memory_order_relaxed); \
        } \
    }

WRAP_DOT(ggml_vec_dot_q4_K_q8_K, 0)
WRAP_DOT(ggml_vec_dot_q5_K_q8_K, 1)
WRAP_DOT(ggml_vec_dot_q6_K_q8_K, 2)
WRAP_DOT(ggml_vec_dot_iq4_xs_q8_K, 3)

__attribute__((destructor)) static void report_dots(void) {
    for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); ++i) {
        for (int j = 0; j < 2; ++j) {
            const uint64_t count = atomic_load_explicit(&totals[i][j].calls, memory_order_relaxed);
            const uint64_t ns = atomic_load_explicit(&totals[i][j].elapsed_ns, memory_order_relaxed);
            if (count) {
                fprintf(stderr, "TG_DOT %s %s samples=%" PRIu64 " mean=%.1f ns aggregate=%.3f ms\n",
                        names[i], j ? "gate-up" : "down", count, (double)ns/count, ns*64/1e6);
            }
        }
    }
}
