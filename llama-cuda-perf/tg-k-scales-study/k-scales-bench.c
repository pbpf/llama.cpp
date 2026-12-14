#define _GNU_SOURCE
#include "ggml.h"
#include "ggml-cpu.h"

#include <dlfcn.h>
#include <err.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { ROWS = 131072, RUNS = 12, PASSES = 6, MAX_THREADS = 6 };
static pthread_barrier_t start, finish;
static ggml_vec_dot_t kernels[2];
static size_t stride;
static int which[RUNS];
static int workers;
static int K;
static const char * weights;

static void * work(void * arg) {
    const int index = *(int *) arg;
    const int first = index * ROWS / workers;
    const int end = (index+1) * ROWS / workers;
    char * activation = malloc(ggml_row_size(GGML_TYPE_Q8_K, K));
    float * output = malloc((end-first)*sizeof(float));
    if (!activation || !output) err(1, "malloc");
    float x[K];
    unsigned seed = 239 + index;
    for (int i = 0; i < K; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = ((int)(seed >> 16) - 32768) / 32768.f;
    }
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, activation, K);
    cpu_set_t current, cpu;
    if (sched_getaffinity(0, sizeof(current), &current) != 0) err(1, "sched_getaffinity");
    int rank = index;
    int core = 0;
    for (; core < CPU_SETSIZE; ++core) {
        if (CPU_ISSET(core, &current) && rank-- == 0) break;
    }
    CPU_ZERO(&cpu);
    CPU_SET(core, &cpu);
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu), &cpu) != 0) errx(1, "pthread_setaffinity_np");

    for (int i = first; i < end; ++i) {
        float ref, candidate;
        const char * w = weights + (size_t) i*stride;
        kernels[0](K, &ref, 0, w, 0, activation, 0, 1);
        for (int v = 1; v < 2; ++v) {
            kernels[v](K, &candidate, 0, w, 0, activation, 0, 1);
            if (memcmp(&ref, &candidate, sizeof(ref)) != 0 || !isfinite(ref)) {
                errx(1, "variant %d row %d expected %a got %a", v, i, (double)ref, (double)candidate);
            }
        }
    }
    for (int r = 0; r < RUNS; ++r) {
        ggml_vec_dot_t dot = kernels[which[r]];
        pthread_barrier_wait(&start);
        for (int pass = 0; pass < PASSES; ++pass) {
            const char * w = weights + (size_t) first*stride;
            for (int i = first; i < end; ++i, w += stride) {
                if (i + 8 < end) {
                    const char * next = w + 8*stride;
                    for (size_t j = 0; j < stride; j += 128) __builtin_prefetch(next + j, 0, 1);
                }
                dot(K, output+i-first, 0, w, 0, activation, 0, 1);
            }
        }
        pthread_barrier_wait(&finish);
    }
    free(output);
    free(activation);
    return NULL;
}

static double tick(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC_RAW, &now);
    return now.tv_sec*1e9 + now.tv_nsec;
}

int main(int argc, char ** argv) {
    if (argc != 5) errx(2, "usage: %s MODEL OFFSET WORKERS q4|q5", argv[0]);
    const int q4 = strcmp(argv[4], "q4") == 0;
    if (!q4 && strcmp(argv[4], "q5") != 0) errx(2, "invalid weight type");
    const enum ggml_type type = q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K;
    K = q4 ? 2048 : 512;
    workers = atoi(argv[3]);
    if (workers < 1 || workers > MAX_THREADS) errx(2, "invalid workers");
    off_t offset = strtoll(argv[2], NULL, 10);
    const long page = sysconf(_SC_PAGE_SIZE);
    off_t aligned = offset / page * page;
    stride = ggml_row_size(type, K);
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) err(1, "model");
    size_t map_size = ROWS*stride + offset - aligned;
    const char * map = mmap(NULL, map_size, PROT_READ, MAP_PRIVATE, fd, aligned);
    if (map == MAP_FAILED) err(1, "mmap");
    close(fd);
    weights = map + offset - aligned;
    ggml_cpu_init();
    const char * names[] = { "control", "simd" };
    kernels[0] = ggml_get_type_traits_cpu(type)->vec_dot;
    void * variants = dlopen("./libk-scales-micro.so", RTLD_NOW | RTLD_LOCAL);
    if (!variants) errx(1, "%s", dlerror());
    kernels[1] = (ggml_vec_dot_t) dlsym(variants, q4 ? "dot_q4_scales" : "dot_q5_scales");
    if (!kernels[1]) errx(1, "%s", dlerror());
    const int order[RUNS] = { 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0 };
    memcpy(which, order, sizeof(order));
    pthread_barrier_init(&start, NULL, workers+1);
    pthread_barrier_init(&finish, NULL, workers+1);
    pthread_t threads[MAX_THREADS];
    int ids[MAX_THREADS];
    for (int i = 0; i < workers; ++i) {
        ids[i] = i;
        if (pthread_create(&threads[i], NULL, work, &ids[i]) != 0) errx(1, "pthread_create");
    }
    for (int i = 0; i < RUNS; ++i) {
        pthread_barrier_wait(&start);
        const double before = tick();
        pthread_barrier_wait(&finish);
        printf("%d %s %.3f ns/row\n", workers, names[which[i]], (tick()-before)/(ROWS*PASSES));
        fflush(stdout);
    }
    for (int i = 0; i < workers; ++i) pthread_join(threads[i], NULL);
    printf("Candidate matched all %d model rows bit for bit.\n", ROWS);
    dlclose(variants);
    munmap((void *) map, map_size);
    return 0;
}
