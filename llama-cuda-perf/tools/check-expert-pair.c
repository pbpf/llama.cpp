#include "ggml.h"
#include "ggml-cpu.h"
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_weights(struct ggml_tensor * t, float * scratch, uint32_t state) {
    const int64_t n = ggml_nelements(t);
    for (int64_t i = 0; i < n; ++i) {
        state = state*1664525u + 1013904223u;
        scratch[i] = (float)((int)(state >> 16) - 32768)/32768.0f;
    }
    if (ggml_quantize_chunk(t->type, scratch, t->data, 0, t->ne[1]*t->ne[2], t->ne[0], NULL) != ggml_nbytes(t)) {
        exit(1);
    }
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    const bool q5_down = argc > 1 && strcmp(argv[1], "--q5-down") == 0;
    const bool expert_activation = argc > 2 && strcmp(argv[2], "--expert-activation") == 0;
    struct ggml_context * ctx = ggml_init((struct ggml_init_params){.mem_size = 32 << 20});
    if (!ctx) {
        return 1;
    }
    const int k = q5_down ? 512 : 2048;
    const int m = q5_down ? 2049 : 129;
    const int experts = 8, slots = 4;
    float * tmp = malloc((size_t)k*m*experts*sizeof(*tmp));
    if (!tmp) {
        ggml_free(ctx);
        return 1;
    }
    struct ggml_tensor * up = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, k, m, experts);
    struct ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_Q5_K, k, m, experts);
    if (!up || !gate) {
        free(tmp);
        ggml_free(ctx);
        return 1;
    }
    fill_weights(up, tmp, 42);
    fill_weights(gate, tmp, 311);
    free(tmp);

    struct ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, expert_activation ? slots : 1, 1);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, 1);
    for (int64_t i = 0; i < ggml_nelements(input); ++i) {
        ((float *) input->data)[i] = (float)((i*19)%101 - 50)/50.0f;
    }
    struct ggml_tensor * out[2] = { ggml_mul_mat_id(ctx, up, input, ids), ggml_mul_mat_id(ctx, gate, input, ids) };
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out[0]);
    ggml_build_forward_expand(graph, out[1]);
    const int32_t routes[][4] = {{-1,2,-1,7}, {2,1,5,0}, {-1,-1,-1,-1}, {7,7,-1,-1}};
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t run = 0; run < sizeof(routes)/sizeof(routes[0]); ++run) {
        memcpy(ids->data, routes[run], sizeof(routes[run]));
        if (ggml_graph_compute_with_ctx(ctx, graph, 8) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            return 1;
        }
        for (int o = 0; o < 2; ++o) {
            const float * v = out[o]->data;
            for (int i = 0; i < m*slots; ++i) {
                if (!isfinite(v[i]) || (routes[run][i/m] == -1 && v[i] != 0.0f)) {
                    ggml_free(ctx);
                    return 1;
                }
                uint32_t bits;
                memcpy(&bits, &v[i], sizeof(bits));
                hash = (hash ^ bits)*UINT64_C(1099511628211);
            }
        }
    }
    printf("Four routes, two projections per route: %016" PRIx64 "\n", hash);
    ggml_free(ctx);
    return 0;
}
