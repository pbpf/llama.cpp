#include "vecdotq.cuh"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "measured-kernels.cu.inc"

#undef CUDA_CHECK
#define CUDA_CHECK(expr) do {                                                    \
    const cudaError_t status = (expr);                                           \
    if (status != cudaSuccess) {                                                \
        std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status));       \
        std::exit(1);                                                           \
    }                                                                           \
} while (false)

using launch_t = void (*)(const void *, const void *, float *, int, int, int, cudaStream_t);

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s GGUF OFFSET WIDTH ROWS\n", argv[0]);
        return 2;
    }
    const int width = std::atoi(argv[3]);
    const int rows = std::atoi(argv[4]);
    if (width <= 0 || width % (2*QK8_0) != 0 || rows <= 0) return 2;
    const int blocks = width / QK8_0;
    const off_t offset = std::strtoll(argv[2], nullptr, 10);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    const off_t aligned = offset / page_size * page_size;
    const size_t skipped = offset - aligned;
    const size_t bytes = size_t(rows)*blocks*sizeof(block_q8_0);
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 1;
    void * mapping = mmap(nullptr, bytes+skipped, PROT_READ, MAP_PRIVATE, fd, aligned);
    close(fd);
    if (mapping == MAP_FAILED) return 1;

    block_q8_0 * weights = nullptr;
    block_q8_1 * input = nullptr;
    float * out = nullptr;
    std::vector<block_q8_1> activation(blocks);
    std::vector<float> reference(rows), current(rows);
    unsigned rng = 88313;
    for (block_q8_1 & b : activation) {
        int sum = 0;
        for (int8_t & q : b.qs) {
            rng = rng*1664525u + 1013904223u;
            q = int(rng >> 24)-128;
            sum += q;
        }
        const float scale = 1.0f/128;
        b.ds = __floats2half2_rn(scale, scale*sum);
    }

    CUDA_CHECK(cudaMalloc(&weights, bytes));
    CUDA_CHECK(cudaMemcpy(weights, static_cast<const char *>(mapping)+skipped, bytes, cudaMemcpyHostToDevice));
    munmap(mapping, bytes+skipped);
    const size_t act_bytes = activation.size()*sizeof(block_q8_1);
    CUDA_CHECK(cudaMalloc(&input, act_bytes));
    CUDA_CHECK(cudaMemcpy(input, activation.data(), act_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&out, rows*sizeof(float)));

    const std::array<launch_t, 4> variants = {
        launch_q8_0_warp_rows<8>, launch_q8_0_reuse<4,2>, launch_q8_0_reuse<8,2>, launch_q8_0_reuse<8,1,true>,
    };
    const std::array<const char *, 4> labels = { "baseline", "pair4", "pair8", "aligned" };
    for (int i = 0; i < int(variants.size()); ++i) {
        variants[i](weights, input, out, rows, width, blocks, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(current.data(), out, rows*sizeof(float), cudaMemcpyDeviceToHost));
        if (i == 0) {
            reference = current;
        } else if (std::memcmp(reference.data(), current.data(), rows*sizeof(float)) != 0) {
            std::fprintf(stderr, "%dx%d %s output mismatch\n", width, rows, labels[i]);
            return 1;
        }
    }

    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    constexpr int rounds = 8;
    const int iterations = bytes > 400*1024*1024 ? 12 : (bytes < 2*1024*1024 ? 384 : 128);
    const int orders[4][4] = { {0,1,2,3}, {1,3,0,2}, {3,2,1,0}, {2,0,3,1} };
    std::array<std::vector<float>, 4> elapsed;
    for (int round = 0; round < rounds; ++round) {
        for (int index : orders[round%4]) {
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iterations; ++i) variants[index](weights, input, out, rows, width, blocks, nullptr);
            CUDA_CHECK(cudaEventRecord(end));
            CUDA_CHECK(cudaEventSynchronize(end));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
            elapsed[index].push_back(1000.0f*ms/iterations);
        }
    }
    for (int i = 0; i < int(variants.size()); ++i) {
        auto & sample = elapsed[i];
        std::sort(sample.begin(), sample.end());
        const float median = (sample[rounds/2] + sample[rounds/2-1])/2;
        std::printf("%d\t%d\t%s\t%.4f\n", width, rows, labels[i], median);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(weights));
    return 0;
}
