#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sched.h>
#include <string_view>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

constexpr int workers = 6;
constexpr int rows = 131072;
constexpr int chunk = 512;
constexpr int passes = 3;

using run_fn = void (*)(ggml_vec_dot_t, int, size_t, const char *, const char *, float *, int);

template<int ahead, int step, int locality>
static void run_rows(ggml_vec_dot_t dot, int width, size_t stride,
                     const char * weights, const char * activation, float * result, int index) {
    constexpr int segments = rows/chunk;
    for (int ordinal = index; ordinal < segments; ordinal += workers) {
        // Spread successive blocks across experts while keeping the rows in
        // each block contiguous, like the single-token expert loop.
        const int segment = (ordinal*103) % segments;
        const int start = segment*chunk;
        const int end = start+chunk;
        const char * weight = weights + size_t(start)*stride;
        for (int r = start; r < end; ++r, weight += stride) {
            if constexpr (ahead > 0) {
                if (r+ahead < end) {
                    const char * next = weight + ahead*stride;
                    for (size_t byte = 0; byte < stride; byte += step) {
                        __builtin_prefetch(next + byte, 0, locality);
                    }
                }
            }
            dot(width, result+r, 0, weight, 0, activation, 0, 1);
        }
    }
}

static void pin_worker(int index) {
    cpu_set_t allowed, mask;
    if (sched_getaffinity(0,sizeof(allowed),&allowed) != 0) std::abort();
    int rank = index;
    int cpu = 0;
    for (; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu,&allowed) && rank-- == 0) break;
    }
    if (cpu == CPU_SETSIZE) std::abort();
    CPU_ZERO(&mask);
    CPU_SET(cpu,&mask);
    if (sched_setaffinity(0,sizeof(mask),&mask) != 0) std::abort();
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fputs("usage: model-rows MODEL OFFSET WIDTH q4|q5|q6|iq4\n", stderr);
        return 2;
    }
    ggml_type type;
    const std::string_view name = argv[4];
    if (name == "q4") type = GGML_TYPE_Q4_K;
    else if (name == "q5") type = GGML_TYPE_Q5_K;
    else if (name == "q6") type = GGML_TYPE_Q6_K;
    else if (name == "iq4") type = GGML_TYPE_IQ4_XS;
    else return 2;

    constexpr std::array<run_fn, 8> variants = {
        run_rows<8,128,1>, run_rows<0,128,1>, run_rows<4,256,1>, run_rows<8,256,1>,
        run_rows<16,256,1>, run_rows<8,128,0>, run_rows<8,256,0>, run_rows<16,256,0>,
    };
    constexpr std::array<const char *, variants.size()> labels = {
        "baseline", "hardware", "4-256-l1", "8-256-l1", "16-256-l1", "8-128-nta", "8-256-nta", "16-256-nta",
    };
    const int width = std::atoi(argv[3]);
    if (width <= 0 || width % 256) return 2;
    const size_t stride = ggml_row_size(type,width);
    const off_t offset = std::strtoll(argv[2],nullptr,10);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    const off_t aligned = offset/page_size*page_size;
    const size_t skip = offset-aligned;
    const size_t bytes = size_t(rows)*stride;
    const int fd = open(argv[1],O_RDONLY);
    if (fd < 0) return 1;
    const void * mapping = mmap(nullptr, bytes+skip, PROT_READ, MAP_PRIVATE, fd, aligned);
    close(fd);
    if (mapping == MAP_FAILED) return 1;
    const char * weights = static_cast<const char *>(mapping)+skip;

    ggml_cpu_init();
    auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
    std::vector<float> values(width);
    std::vector<char> activation(ggml_row_size(GGML_TYPE_Q8_K,width));
    unsigned rng = 88313;
    for (float & value : values) {
        rng = rng*1664525u + 1013904223u;
        value = (int(rng>>16)-32768)/32768.f;
    }
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(values.data(),activation.data(),width);

    std::vector<float> reference(rows), output(rows);
    std::barrier start(workers+1), finish(workers+1);
    std::array<std::vector<double>,variants.size()> results;
    std::vector<int> order;
    for (int round = 0; round < 8; ++round) {
        for (int k = 0; k < int(variants.size()); ++k) {
            const int i = round%2 ? int(variants.size())-1-k : k;
            order.push_back((i+round/2)%variants.size());
        }
    }
    std::vector<std::thread> threads;
    for (int i = 0; i < workers; ++i) {
        threads.emplace_back([&,i] {
            pin_worker(i);
            variants[0](dot,width,stride,weights,activation.data(),reference.data(),i);
            for (int variant : order) {
                start.arrive_and_wait();
                for (int pass = 0; pass < passes; ++pass) {
                    variants[variant](dot,width,stride,weights,activation.data(),output.data(),i);
                }
                finish.arrive_and_wait();
            }
        });
    }
    auto time = [] { return std::chrono::steady_clock::now(); };
    for (int variant : order) {
        const auto before = time();
        start.arrive_and_wait();
        finish.arrive_and_wait();
        const double elapsed = std::chrono::duration<double,std::nano>(time()-before).count();
        if (std::memcmp(reference.data(),output.data(),rows*sizeof(float)) != 0) {
            std::fprintf(stderr,"%s has mismatched output\n",labels[variant]);
            std::abort();
        }
        results[variant].push_back(elapsed/(rows*passes));
    }
    for (auto & thread : threads) thread.join();
    for (size_t i = 0; i < variants.size(); ++i) {
        auto & times = results[i];
        std::sort(times.begin(),times.end());
        std::printf("%s\t%s\t%.3f\n",argv[4],labels[i],(times[3]+times[4])/2);
    }
    munmap(const_cast<void *>(mapping),bytes+skip);
}
