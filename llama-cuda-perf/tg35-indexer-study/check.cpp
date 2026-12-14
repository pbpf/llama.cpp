#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct shape {
    int pools;
    int selected;
    int cells_per_pool;
    bool use_top_k;
};

static bool check(ggml_backend_t backend, const shape & s, int iterations) {
    constexpr int tail_count = 3;
    const int n_kv = s.pools*s.cells_per_pool + tail_count;
    const int n_out = (s.selected*s.cells_per_pool + tail_count + 255)/256*256;
    ggml_context * ctx = ggml_init({1 << 20, nullptr, true});
    ggml_tensor * score = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.pools);
    ggml_tensor * picks = s.use_top_k ? ggml_top_k(ctx, score, s.selected) : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.selected);
    ggml_tensor * cells = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.cells_per_pool, s.pools);
    ggml_tensor * tail = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tail_count);
    ggml_tensor * args[] = {picks, score, cells, tail};
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_tensor * outputs[3];
    const ggml_type types[] = {GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_F32};
    for (int i = 0; i < 3; ++i) {
        outputs[i] = ggml_custom_4d(ctx, types[i], n_out, 1, 1, 1, args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
        outputs[i]->op_params[GGML_INTERNAL_OP_PARAMS] = n_kv;
        outputs[i]->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 1;
        ggml_build_forward_expand(graph, outputs[i]);
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }
    std::vector<float> scores(s.pools);
    std::vector<int32_t> cell_indexes(s.pools*s.cells_per_pool);
    std::vector<int32_t> selected(s.selected);
    const int32_t extra[] = {n_kv - 3, -1, n_kv};
    for (int p = 0; p < s.pools; ++p) {
        scores[p] = p % 17 == 0 ? -INFINITY : float((p*131) % 173)/13.0f;
    }
    for (size_t i = 0; i < cell_indexes.size(); ++i) {
        cell_indexes[i] = i % 101 == 0 ? n_kv : int(i);
    }
    ggml_backend_tensor_set(score, scores.data(), 0, ggml_nbytes(score));
    ggml_backend_tensor_set(cells, cell_indexes.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_set(tail, extra, 0, sizeof(extra));
    if (!s.use_top_k) {
        for (int i = 0; i < s.selected; ++i) {
            selected[i] = (i*71 + i/3) % s.pools;
        }
        selected[0] = -1;
        selected[1] = INT32_MAX;
        selected[2] = selected[3];
        ggml_backend_tensor_set(picks, selected.data(), 0, ggml_nbytes(picks));
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_get(picks, selected.data(), 0, ggml_nbytes(picks));
    std::sort(selected.begin(), selected.end());
    std::vector<int32_t> expected(n_out, -1);
    for (int i = 0; i < s.selected; ++i) {
        const int p = selected[i];
        if (p >= 0 && p < s.pools && scores[p] > -INFINITY) {
            for (int j = 0; j < s.cells_per_pool; ++j) {
                const int32_t cell = cell_indexes[p*s.cells_per_pool+j];
                expected[i*s.cells_per_pool+j] = cell < n_kv ? cell : -1;
            }
        }
    }
    expected[s.selected*s.cells_per_pool] = extra[0];
    std::vector<int32_t> actual(n_out);
    std::vector<ggml_fp16_t> mask16(n_out);
    std::vector<float> mask32(n_out);
    ggml_backend_tensor_get(outputs[0], actual.data(), 0, ggml_nbytes(outputs[0]));
    ggml_backend_tensor_get(outputs[1], mask16.data(), 0, ggml_nbytes(outputs[1]));
    ggml_backend_tensor_get(outputs[2], mask32.data(), 0, ggml_nbytes(outputs[2]));
    bool ok = actual == expected;
    for (int i = 0; i < n_out; ++i) {
        const float mask = expected[i] < 0 ? -INFINITY : 0.0f;
        ok &= mask32[i] == mask && ggml_fp16_to_fp32(mask16[i]) == mask;
    }

    ggml_backend_graph_compute(backend, graph);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
    }
    ggml_backend_synchronize(backend);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto us = std::chrono::duration<double, std::micro>(elapsed).count()/iterations;
    std::printf("pools=%d picks=%d block=%d top_k=%d outputs=%s graph_us=%.2f\n",
                s.pools, s.selected, s.cells_per_pool, s.use_top_k, ok ? "exact" : "mismatch", us);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    const bool cpu = argc > 1 && std::strcmp(argv[1], "--cpu") == 0;
    ggml_backend_t backend = cpu ? ggml_backend_cpu_init() : ggml_backend_cuda_init(0);
    if (!backend) {
        return 2;
    }
    const shape shapes[] = {
        {64, 64, 4, true},
        {127, 127, 4, true},
        {1024, 113, 4, false},
        {1024, 129, 4, false},
        {4096, 257, 4, false},
        {4160, 512, 4, false},
        {4160, 512, 4, true},
    };
    bool ok = true;
    for (const shape & s : shapes) {
        ok &= check(backend, s, cpu ? 20 : 200);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
