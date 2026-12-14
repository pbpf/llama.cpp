template<int rows_per_block>
static __global__ void mul_mat_vec_q8_0_warp_rows(
        const block_q8_0 * __restrict__ x, const block_q8_1 * __restrict__ y,
        float * __restrict__ dst, int nrows, int nblocks, int stride_row) {
    const int row = rows_per_block*blockIdx.x + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    constexpr int warp_size = 32;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes_per_quant_block = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi/vdr;
    const int lane = threadIdx.x;
    const int iqs = vdr*(lane % lanes_per_quant_block);
    const block_q8_0 * x_row = x + size_t(row)*stride_row;
    float sum = 0.0f;

    for (int block = lane/lanes_per_quant_block; block < nblocks; block += warp_size/lanes_per_quant_block) {
        sum += vec_dot_q8_0_q8_1(x_row, y + block, block, iqs);
    }

    sum = warp_reduce_sum<warp_size>(sum);
    if (lane == 0) {
        dst[row] = sum;
    }
}

template<int rows_per_block>
static void launch_q8_0_warp_rows(const void * x, const void * y, float * dst, int nrows, int ncols, int stride_row, cudaStream_t stream) {
    const dim3 block(32, rows_per_block);
    const int grid = 1 + (nrows - 1)/rows_per_block;
    mul_mat_vec_q8_0_warp_rows<rows_per_block><<<grid, block, 0, stream>>>(
            static_cast<const block_q8_0 *>(x), static_cast<const block_q8_1 *>(y), dst, nrows, ncols/QK8_0, stride_row);
}
template<bool aligned_weights>
static __device__ __forceinline__ float q8_0_dot_reuse(
        const block_q8_0 & weight, const int * activation, float activation_scale, int iqs, int block) {
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;

    int v[vdr];
    if constexpr (aligned_weights) {
        static_assert(vdr == 2);
        static_assert(sizeof(block_q8_0) == 34);
        const auto * packed = reinterpret_cast<const uint32_t *>(&weight);
        if (block & 1) {
            // Odd blocks start at a two-byte offset, so their values are aligned.
            v[0] = get_int_b4(weight.qs, iqs + 0);
            v[1] = get_int_b4(weight.qs, iqs + 1);
        } else {
            const uint32_t a = packed[iqs + 0];
            const uint32_t b = packed[iqs + 1];
            // The dispatch requires an even block count. The last read can
            // include the scale of the following block in the same row.
            const uint32_t c = packed[iqs + 2];
            v[0] = __funnelshift_r(a, b, 16);
            v[1] = __funnelshift_r(b, c, 16);
        }
    } else {
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
            v[i] = get_int_b2(weight.qs, iqs + i);
        }
    }
    return vec_dot_q8_0_q8_1_impl<float, vdr>(v, activation, weight.d, activation_scale);
}

template<int warps, int rows_per_warp, bool aligned_weights = false>
static __global__ void mul_mat_vec_q8_0_reuse(
        const block_q8_0 * __restrict__ x, const block_q8_1 * __restrict__ y,
        float * __restrict__ dst, int nrows, int nblocks, int stride_row) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes_per_quant_block = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi/vdr;
    const int row = warps*rows_per_warp*blockIdx.x + threadIdx.y;
    const int first_block = threadIdx.x/lanes_per_quant_block;
    const int iqs = vdr*(threadIdx.x % lanes_per_quant_block);
    if (row >= nrows) {
        return;
    }

    float sum[rows_per_warp] = {};
    for (int block = first_block; block < nblocks; block += warp_size/lanes_per_quant_block) {
        int activation[vdr];
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
            activation[i] = get_int_b4(y[block].qs, iqs + i);
        }
        const float scale = __low2half(y[block].ds);
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            const int output = row + i*warps;
            if (i == 0 || output < nrows) {
                sum[i] += q8_0_dot_reuse<aligned_weights>(x[size_t(output)*stride_row + block], activation, scale, iqs, block);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < rows_per_warp; ++i) {
        const int output = row + i*warps;
        const float value = warp_reduce_sum<warp_size>(sum[i]);
        if (threadIdx.x == 0 && (i == 0 || output < nrows)) {
            dst[output] = value;
        }
    }
}

template<int warps, int rows_per_warp, bool aligned_weights = false>
static void launch_q8_0_reuse(const void * x, const void * y, float * dst, int nrows, int ncols, int stride_row, cudaStream_t stream) {
    constexpr int rows = warps*rows_per_warp;
    const dim3 block(WARP_SIZE, warps);
    const int grid = 1 + (nrows - 1)/rows;
    mul_mat_vec_q8_0_reuse<warps, rows_per_warp, aligned_weights><<<grid, block, 0, stream>>>(
        static_cast<const block_q8_0 *>(x), static_cast<const block_q8_1 *>(y), dst, nrows, ncols/QK8_0, stride_row);
}
