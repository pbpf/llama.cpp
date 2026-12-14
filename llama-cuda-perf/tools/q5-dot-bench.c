#include "ggml.h"
#include "ggml-cpu.h"
#include <dlfcn.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec*1e9 + ts.tv_nsec;
}

static void fill(float * a, size_t len, uint32_t seed) {
    for (size_t i = 0; i < len; ++i) {
        seed = seed*1664525u + 1013904223u;
        a[i] = (float)((int)(seed >> 16) - 32768)/32768.0f;
    }
}

int main(int argc, char ** argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s input_length working_set_mib [q4]\n", argv[0]);
        return 2;
    }
    const int k = atoi(argv[1]);
    const int mib = atoi(argv[2]);
    const bool q4 = argc == 4 && strcmp(argv[3], "q4") == 0;
    const enum ggml_type type = q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K;
    if (k < 256 || k > 4096 || k % 256 || mib < 1 || mib > 128) {
        return 2;
    }
    ggml_cpu_init();
    const size_t stride = ggml_row_size(type, k);
    const size_t block_rows = 64;
    const size_t tile_bytes = stride*block_rows;
    const size_t tiles = ((size_t)mib << 20)/tile_bytes + 1;
    const size_t nrows = tiles*block_rows;
    const size_t reps = ((size_t)240 << 20)/(tiles*tile_bytes) + 1;
    char * weights = malloc(tiles*tile_bytes);
    float * input = malloc((size_t)k*block_rows*sizeof(float));
    char * y = malloc(ggml_row_size(GGML_TYPE_Q8_K, k));
    float * result = malloc(nrows*sizeof(float));
    if (!weights || !input || !y || !result) {
        return 1;
    }
    fill(input, (size_t)k*block_rows, 372);
    if (ggml_quantize_chunk(type, input, weights, 0, block_rows, k, NULL) != tile_bytes) {
        return 1;
    }
    for (size_t j = 1; j < tiles; ++j) {
        memcpy(weights + j*tile_bytes, weights, tile_bytes);
    }
    fill(input, k, 91);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input, y, k);
    ggml_vec_dot_t dot = ggml_get_type_traits_cpu(type)->vec_dot;
    typedef void (*pair_t)(float *, const void *, const void *, const void *);
    pair_t pair = NULL;
    if (getenv("GGML_EXPERT_BENCH_PAIR") || getenv("GGML_Q5_BENCH_PAIR")) {
        pair = (pair_t)dlsym(RTLD_DEFAULT, q4 ? "ggml_vec_dot_q4_K_q8_K_2048_pair" : "ggml_vec_dot_q5_K_q8_K_512_pair");
        if (!pair || k != (q4 ? 2048 : 512)) {
            fprintf(stderr, "the paired %s kernel is unavailable for k=%d\n", ggml_type_name(type), k);
            return 1;
        }
    }

    for (int round = 0; round < 4; ++round) {
        const double start = now_ns();
        for (size_t rep = 0; rep < reps; ++rep) {
            if (pair) {
                for (size_t r = 0; r < nrows; r += 2) {
                    pair(result + r, weights + r*stride, weights + (r + 1)*stride, y);
                }
            } else {
                for (size_t r = 0; r < nrows; ++r) {
                    dot(k, result + r, 0, weights + r*stride, 0, y, 0, 1);
                }
            }
        }
        const double elapsed = now_ns() - start;
        uint64_t hash = UINT64_C(14695981039346656037);
        for (size_t r = 0; r < nrows; ++r) {
            uint32_t bits;
            if (!isfinite(result[r])) {
                return 1;
            }
            memcpy(&bits, &result[r], sizeof(bits));
            hash = (hash ^ bits)*UINT64_C(1099511628211);
        }
        printf("k=%d MiB=%d round=%d %.2f ns/row %016" PRIx64 "\n",
                k, mib, round + 1, elapsed/(nrows*reps), hash);
    }
    free(weights);
    free(input);
    free(y);
    free(result);
    return 0;
}
