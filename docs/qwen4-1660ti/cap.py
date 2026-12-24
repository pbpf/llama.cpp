from pathlib import Path
p=Path('fusion/ggml/src/ggml-cuda/CMakeLists.txt')
s=p.read_text().replace('        target_compile_definitions(ggml-cuda PRIVATE GGML_CUDA_TU116_DP4A)','''        file(GLOB TU116_MMQ "template-instances/mmq*.cu")
        set_property(SOURCE ggml-cuda.cu mmq.cu ${TU116_MMQ} APPEND PROPERTY COMPILE_DEFINITIONS GGML_CUDA_TU116_DP4A)''').replace('target_compile_definitions(ggml-cuda PRIVATE GGML_CUDA_TU116_MMVQ)','set_property(SOURCE mmvq.cu APPEND PROPERTY COMPILE_DEFINITIONS GGML_CUDA_TU116_MMVQ)')
p.write_text(s)
p=Path('fusion/src/llama-moe-cache.cpp')
s=p.read_text()
def insert_after(marker,txt):
 global s
 assert s.count(marker)==1
 s=s.replace(marker,marker+txt)
insert_after('''        while (borrow_n_tokens > 0 && offloads(borrow_n_tokens)) {
            borrow_n_tokens--;
        }''','''

        // Limit the lifetime of the borrowed banks independently of the
        // scheduler's CPU/GPU threshold. A larger graph still uses the host
        // weights and invalidates the borrowed slots before the next decode.
        if (const char * limit = std::getenv("LLAMA_MOE_BORROW_MAX_TOKENS")) {
            char * end = nullptr;
            const long cap = std::strtol(limit, &end, 10);
            if (end != limit && *end == 0 && cap >= 0 && cap <= max_batch) {
                borrow_n_tokens = std::min(borrow_n_tokens, (uint32_t) cap);
                LLAMA_LOG_INFO("%s: expert scratch reuse limited to %u tokens\\n", __func__, borrow_n_tokens);
            } else {
                LLAMA_LOG_WARN("%s: invalid LLAMA_MOE_BORROW_MAX_TOKENS, ignoring\\n", __func__);
            }
        }''')
insert_after('''        const bool host = groups[l.ig].host;''','''
        if (is_borrowed(l.ig) && !build_has_banks(groups[l.ig].id)) {
            return nullptr;
        }''')
insert_after('''    std::vector<ggml_backend_t> borrow_backends() const {
        std::vector<ggml_backend_t> res;''','''
        if (borrow_n_tokens == 0) {
            return res;
        }''')
p.write_text(s)
