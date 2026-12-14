from sparse import *
unit='mmq.cu'
def make():
    s=contents(unit)
    s=replace(s,'''        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);''','''        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);

        // The mean hides the long tail of experts processing many tokens.
        // Widen the prompt tile to reduce repeated weight loads.
        if (ids && ne12 >= 256 && ggml_cuda_mmq_use_tu116_dp4a(cc) &&
            (src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_Q4_0)) {
            static const int expert_tile = [] {
                const char * option = getenv("GGML_CUDA_EXPERT_TILE");
                return option ? atoi(option) : 0;
            }();
            if (expert_tile >= 8 && expert_tile <= 64 && expert_tile % 8 == 0) {
                const auto candidate = ggml_cuda_mmq_get_config(src0->type, expert_tile, fallback, cc, prec_src1);
                if (candidate.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(candidate, cc) <= smpbo) {
                    J_best = candidate.J;
                    nthreads_best = candidate.nthreads;
                }
            }
        }
    }
    GGML_ASSERT(J_best > 0);''')
    cuda('tile','guard',{unit:s},[unit])
if __name__=='__main__':make()
