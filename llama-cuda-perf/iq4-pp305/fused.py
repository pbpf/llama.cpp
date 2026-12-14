from sparse import *
unit='mmq.cu'
head='mmq.cuh'
def fused():
    s=contents(head)
    s=replace(s,'''    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);

#if defined(BLACKWELL_MMA_AVAILABLE)''','''    constexpr int y_stride = GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);
#if defined(GGML_CUDA_TU116_DP4A) && __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    constexpr bool paired_y = J <= 32 && (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_0);
#else
    constexpr bool paired_y = false;
#endif
    int * tile_x = tile_y + y_stride*(paired_y ? 2 : 1);

#if defined(BLACKWELL_MMA_AVAILABLE)''')
    s=replace(s,'''        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();''','''        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                const int l = l0 + threadIdx.y*warp_size + threadIdx.x;
                tile_y[l] = by0[l];
                if constexpr (paired_y) {
                    tile_y[y_stride + l] = by0[ncols_y*sz + l];
                }
            }
        }

        __syncthreads();
        vec_dot(tile_x, tile_y, sum, 0);
        if constexpr (paired_y) {
            // Each half has its own shared-memory range. The two dot products
            // still accumulate in their original order.
            vec_dot(tile_x, tile_y + y_stride, sum, MMQ_TILE_NE_K);
            __syncthreads();
            continue;
        }
        __syncthreads();''')
    s=replace(s,'''    return nbs_ids + nbs_x + GGML_PAD(nbs_y, config.nthreads*sizeof(int));''','''    const bool paired_y = ggml_cuda_mmq_use_tu116_dp4a(cc) && config.J <= 32 &&
                          (config.type == GGML_TYPE_IQ4_XS || config.type == GGML_TYPE_Q4_0);
    return nbs_ids + nbs_x + GGML_PAD(nbs_y, config.nthreads*sizeof(int))*(paired_y ? 2 : 1);''')
    return {head:s}
def ptx():
    h='mmq-vec-dot.cuh'
    s=contents(h)
    a=s.index('ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a(')
    b=s.index('template <ggml_type type, int J, bool fallback,',a)
    x=s[a:b]
    pos=x.index('                sum[j0/nwarps')
    repl='''#if defined(GGML_CUDA_TU116_DP4A) && __CUDA_ARCH__ == GGML_CUDA_CC_TURING
                if constexpr (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_0) {
                    const int * vx = &x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0];
                    const int * vy = &y_qs[j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K];
                    int sum_even = 0;
                    int sum_odd = 0;
#pragma unroll
                    for (int q = 0; q < VDR_Q8_0_Q8_1_MMQ; q += 2) {
                        asm("dp4a.s32.s32 %0, %1, %2, %0;"
                            : "+r"(sum_even) : "r"(vx[q]), "r"(vy[q]));
                        asm("dp4a.s32.s32 %0, %1, %2, %0;"
                            : "+r"(sum_odd) : "r"(vx[q+1]), "r"(vy[q+1]));
                    }
                    const float dx = x_df[i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + k0/QI8_0];
                    const float dy = y_df[j*MMQ_TILE_Y_K + (k0/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                    sum[j0/nwarps*I/warp_size + i0/warp_size] += dx*dy*(float) (sum_even + sum_odd);
                    continue;
                }
#endif
'''
    return {h:s[:a+pos]+repl+s[a+pos:]}
if __name__=='__main__':
    units=[unit]+[f'template-instances/mmq-instance-{typ}.cu' for typ in ['iq4_xs','q4_0']]
    cuda('fused','guard',fused(),units)
    if '--ptx' in sys.argv:cuda('ptx','guard',{**fused(),**ptx()},units)
