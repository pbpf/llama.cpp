#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cub/block/block_radix_sort.cuh>

// Decode emits only one selection row. Sort its picks once and use each sorted
// pick for all cells of its pool instead of ranking every output cell separately.
template <typename T, int items>
static __global__ void top_k_rows_ordered_cuda_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int n_res, const int n_kv, const int n_top, const int n_pick, const int n_blk, const int n_extra,
        const int64_t sk0, const int64_t ss0, const int64_t sb0, const int64_t sb1, const int64_t se0) {
    constexpr int threads = 128;
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    __shared__ int32_t sorted[items > 0 ? threads*items : 1];
    if constexpr (items > 0) {
        using sort_type = cub::BlockRadixSort<int32_t, threads, items>;
        __shared__ typename sort_type::TempStorage temp;
        int32_t keys[items];
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int k = threadIdx.x*items + i;
            keys[i] = k < n_top ? top_k[k*sk0] : INT_MAX;
        }
        sort_type(temp).Sort(keys);
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            sorted[threadIdx.x*items + i] = keys[i];
        }
        __syncthreads();
    }

    for (int e = threadIdx.x; e < n_res; e += threads) {
        int32_t c = -1;
        const int selected = n_top*n_blk;
        if (e < selected) {
            const int rank = e / n_blk;
            const int32_t p = items ? sorted[rank] : rank;
            if (p >= 0 && p < n_pick && (!score || score[p*ss0] > -INFINITY)) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < selected + n_extra) {
            c = extra[(e - selected)*se0];
        }
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[e] = c;
        } else {
            dst[e] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

template <typename T>
static bool top_k_rows_ordered_cuda(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * top_k,
        const ggml_tensor * score, const ggml_tensor * blocks, const ggml_tensor * extra,
        int64_t n_res, int32_t n_kv, int64_t n_pick) {
    const int64_t n_top = top_k->ne[0];
    const int64_t n_blk = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    if (ggml_nrows(dst) != 1 || ggml_nrows(top_k) != 1 || n_top <= 0 ||
            n_res < n_top*n_blk + n_extra || n_res > 4096 || n_pick > INT_MAX ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_TURING) {
        return false;
    }
    // ggml_top_k returns a permutation when it selects every score. The
    // ordered output is then the identity permutation, including masked picks.
    const bool selects_all = n_top == n_pick && score &&
        top_k->op == GGML_OP_TOP_K && top_k->src[0] == score && n_pick == score->ne[0];
    if (!selects_all && n_top > 512) {
        return false;
    }

    const auto launch = [&](auto kernel) {
        constexpr size_t si = sizeof(int32_t);
        const ggml_cuda_kernel_launch_params params(dim3(1), dim3(128), 0, ctx.stream());
        ggml_cuda_kernel_launch(kernel, params,
            (const int32_t *) top_k->data, score ? (const float *) score->data : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr, extra ? (const int32_t *) extra->data : nullptr,
            (T *) dst->data, (int) n_res, n_kv, (int) n_top, (int) n_pick, (int) n_blk, (int) n_extra,
            top_k->nb[0]/si, score ? score->nb[0]/sizeof(float) : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0, extra ? extra->nb[0]/si : 0);
    };
    if (selects_all) {
        launch(top_k_rows_ordered_cuda_kernel<T, 0>);
    } else if (n_top <= 128) {
        launch(top_k_rows_ordered_cuda_kernel<T, 1>);
    } else if (n_top <= 256) {
        launch(top_k_rows_ordered_cuda_kernel<T, 2>);
    } else {
        launch(top_k_rows_ordered_cuda_kernel<T, 4>);
    }
    return true;
}
#endif
