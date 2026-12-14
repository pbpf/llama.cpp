import cpu
from window import change
from pathlib import Path
s=(cpu.src/cpu.cpu).read_text()
assert s==Path('../tg-iq4-study/control/ggml/src/ggml-cpu/ggml-cpu.c').read_text()
s=change(s,'''    if (convert && count > 0) {''','''    // Prime the first rows while all workers are still preparing the inputs.
    const int64_t work = rows*count;
    const int64_t begin = ith*work/nth;
    const int64_t end = (ith + 1)*work/nth;
    const bool iq4_pair = second && src0->type == GGML_TYPE_IQ4_XS &&
                          second->src[0]->type == GGML_TYPE_IQ4_XS && ggml_cpu_expert_prefetch_rows > 0;
    if (iq4_pair && begin < end) {
        const int slot = active_slots[begin/rows];
        const char * w = (const char *) src0->data + experts[slot]*src0->nb[2];
        const int64_t first = begin%rows;
        const int64_t stop = MIN(rows, first + MIN(end - begin, 3));
        for (int64_t row = first; row < stop; ++row) {
            ggml_cpu_prefetch_expert_row(w, row - ggml_cpu_expert_prefetch_rows, stop, src0->nb[1]);
        }
    }
    if (convert && count > 0) {''')
s=change(s,'''    const int64_t work = rows*count;
    const int64_t end = (ith + 1)*work/nth;
    for (int64_t i = ith*work/nth; i < end;) {''','''    for (int64_t i = begin; i < end;) {''')
s=change(s,'''        for (int64_t row = start_row; row < end_row; ++row) {
            ggml_cpu_prefetch_expert_row(weights, row, end_row, src0->nb[1]);''','''        // Use the final prefetch slots of gate for the same worker's up slice.
        const int64_t cross = iq4_pair ? MAX(start_row, end_row - ggml_cpu_expert_prefetch_rows) : end_row;
        for (int64_t row = start_row; row < cross; ++row) {
            ggml_cpu_prefetch_expert_row(weights, row, end_row, src0->nb[1]);''')
s=change(s,'''            const ggml_vec_dot_t dot2 = type_traits_cpu[second_weights->type].vec_dot;''','''            const ggml_vec_dot_t dot2 = type_traits_cpu[second_weights->type].vec_dot;
            for (int64_t row = cross; row < end_row; ++row) {
                ggml_cpu_prefetch_expert_row(weights2, start_row + (row - cross) - ggml_cpu_expert_prefetch_rows,
                                            end_row, second_weights->nb[1]);
                dot(k, output + row, 0, weights + row*src0->nb[1], 0, vec, 0, 1);
            }''')
s=change(s,"        const int64_t end = (((ith + 1) * (k/block))/nth)*block;",
         "        const int64_t block_end = (((ith + 1) * (k/block))/nth)*block;")
a=s.index("const int64_t block_end")
b=s.index("ggml_barrier(params->threadpool)",a)
s=s[:a]+s[a:b].replace("output, end - start","output, block_end - start")+s[b:]
cpu.make('ahead' ,'winblend',{cpu.cpu:s,cpu.quant:cpu.blended()})
