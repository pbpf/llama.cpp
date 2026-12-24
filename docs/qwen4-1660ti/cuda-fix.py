from pathlib import Path
p=Path('fusion/ggml/src/ggml-cuda/mmvq.cu')
s=p.read_text().replace('if (type_x == GGML_TYPE_Q8_0 && !ids && ncols_dst == 1 && nrows_x >= 256 &&','if (type_dst == GGML_TYPE_F32 && type_x == GGML_TYPE_Q8_0 && !ids && ncols_dst == 1 && nrows_x >= 256 &&').replace('!fusion.gate_bias && !fusion.shared_up &&','!fusion.gate_bias && !fusion.shared_up && !fusion.x_scale && !fusion.gate_scale &&')
for n in [4,8]:
 s=s.replace(f'launch_q8_0_warp_rows<{n}>(vx, vy, dst,',f'launch_q8_0_warp_rows<{n}>(vx, vy, static_cast<float *>(dst),')
p.write_text(s)
p=p.with_name('mmq-config.cuh')
p.write_text(p.read_text().replace('static inline bool ggml_cuda_mmq_use_tu116_dp4a','static constexpr __host__ bool ggml_cuda_mmq_use_tu116_dp4a'))
p=p.with_name('mmid.cu')
s=p.read_text()
def repl(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
repl('#include "mmid.cuh"','#include "mmid.cuh"\n\n#include <cstdlib>')
repl('const int64_t stride_col_dst) {\n    typedef','const int64_t stride_col_dst, const bool by_expert) {\n    typedef')
repl('tile_width) + max(expert, 0)]','tile_width) + (by_expert ? max(expert, 0) : 0)]')
repl('tile_spec[fastdiv(nex_prev + n_dumped + tile_width.z - 1, tile_width) + expert]', '''const int tail = by_expert ? nex_prev + n_dumped : n_tokens*n_expert_used;
    tile_spec[fastdiv(tail + tile_width.z - 1, tile_width) + expert]''')
repl('    mm_ids_helper<n_expert_used_template, type_dst><<<num_blocks', '''    // A/B switch for the legacy layout. Both layouts use exactly the same number of tiles.
    static const bool by_expert = [] {
        const char * value = std::getenv("GGML_CUDA_MOE_EXPERT_ORDER");
        return !value || std::atoi(value) != 0;
    }();
    mm_ids_helper<n_expert_used_template, type_dst><<<num_blocks''')
repl('dst, n_experts, nrows, stride_channel_dst, stride_col_dst);','dst, n_experts, nrows, stride_channel_dst, stride_col_dst, by_expert);')
p.write_text(s)
