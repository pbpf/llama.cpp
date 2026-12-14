#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t bytes = 256ULL << 20;
    const size_t vectors = bytes / sizeof(__m256i);
    const int passes = 24;
    __m256i * data = aligned_alloc(64, bytes);
    if (!data) {
        return 1;
    }
    for (size_t i = 0; i < vectors; ++i) {
        data[i] = _mm256_set1_epi64x((long long)i);
    }

    for (int threads = 1; threads <= 8; threads += threads == 1 ? 1 : 2) {
        for (int rep = 0; rep < 3; ++rep) {
            uint64_t checksum = 0;
            const double start = omp_get_wtime();
            #pragma omp parallel num_threads(threads) reduction(+:checksum)
            {
                const size_t first = vectors*(size_t)omp_get_thread_num()/threads;
                const size_t last = vectors*(size_t)(omp_get_thread_num()+1)/threads;
                __m256i sum = _mm256_setzero_si256();
                for (int p = 0; p < passes; ++p) {
                    asm volatile("" : : "r"(data) : "memory");
                    for (size_t i = first; i < last; ++i) {
                        sum = _mm256_add_epi64(sum, data[i]);
                    }
                }
                uint64_t lanes[4];
                _mm256_storeu_si256((__m256i *)lanes, sum);
                checksum += lanes[0]+lanes[1]+lanes[2]+lanes[3];
            }
            const double seconds = omp_get_wtime() - start;
            if (checksum != 4ULL*passes*(vectors*(vectors - 1)/2)) {
                free(data);
                return 1;
            }
            printf("%d threads repetition %d %.2f GB/s\n", threads, rep + 1, (double)bytes*passes/seconds/1e9);
        }
    }
    free(data);
}
