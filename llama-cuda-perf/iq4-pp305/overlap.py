from pipeline import *
def edit(parent):
    m={k:(parent/k).read_text() for k in [h,f,c]}
    for key in [h,f]:
        m[key]=replace(m[key],
            'const ggml_tensor * w, ggml_tensor * dst, int64_t & begin)',
            'const ggml_tensor * w, ggml_tensor * dst, const std::vector<bool> & used, int64_t & begin)')
    m[h]=replace(m[h],'    void prefetch_next(','''    void join_window(ggml_backend_t backend);
    void prefetch_next(''')
    s=m[f]
    s=replace(s,'    ggml_backend_event_ptr stage_start;', '''    ggml_backend_event_ptr stage_start;
    ggml_backend_event_ptr stage_done;
    bool stage_pending = false;''')
    s=replace(s,'                stage_start.reset(ggml_backend_event_new(dev));','''                stage_start.reset(ggml_backend_event_new(dev));
                stage_done.reset(ggml_backend_event_new(dev));''')
    s=replace(s,'                if (stage_start && stage_stream) {\n                    stage_ctx = init_ctx(2);','''                if (stage_start && stage_done && stage_stream) {
                    stage_ctx = init_ctx(3);''')
    begin=s.index('    // The CUDA copy orders both streams',s.index('int64_t llama_moe_cache::take_window'))
    end=s.index('void llama_moe_cache::prefetch_next',begin)
    s=s[:begin]+'''    const int64_t first = p.stage_first;
    int64_t count = p.stage_view->ne[2];
    const int64_t last = first + count;
    GGML_ASSERT((int64_t) used.size() == dst->ne[2]);
    // Leave boundary padding to the normal path when the last selected
    // expert has no following expert in this window.
    if (last < dst->ne[2] && used[last - 1] && !used[last]) {
        --count;
    }
    if (count == 0) {
        return 0;
    }

    ggml_tensor * staged = ggml_view_3d(p.stage_ctx.get(), p.stage_view, dst->ne[0], dst->ne[1],
                                      count, dst->nb[1], dst->nb[2], 0);
    ggml_tensor * target = ggml_view_3d(p.stage_ctx.get(), dst, dst->ne[0], dst->ne[1],
                                      count, dst->nb[1], dst->nb[2], first*dst->nb[2]);
    ggml_backend_view_init(staged);
    ggml_backend_view_init(target);

    // The main stream can write everything outside this window while the
    // auxiliary stream copies the window. Wait for earlier users of dst
    // before the copy and join the streams before the matmul reads it.
    GGML_ASSERT(!p.stage_pending);
    ggml_backend_event_record(p.stage_start.get(), backend);
    ggml_backend_event_wait(p.stage_stream.get(), p.stage_start.get());
    ggml_backend_tensor_copy_async(p.stage_stream.get(), p.stage_stream.get(), staged, target);
    ggml_backend_event_record(p.stage_done.get(), p.stage_stream.get());
    p.stage_pending = true;
    p.staged_bytes += ggml_nbytes(target);
    begin = first;
    return first + count;
}

void llama_moe_cache::join_window(ggml_backend_t backend) {
    auto & p = *pimpl;
    if (p.stage_pending) {
        GGML_ASSERT(backend == p.devices[0].backend);
        ggml_backend_event_wait(backend, p.stage_done.get());
        p.stage_pending = false;
    }
}

'''+s[end:]
    m[f]=s
    s=m[c]
    a=s.index('    int64_t end = prefetch ?')
    b=s.index('    for (int64_t first',a)
    s=s[:a]+'''    const int64_t end = prefetch ? lctx->moe_cache->take_window(backend, src, dst, st.used, begin) : 0;
'''+s[b:]
    s=replace(s,'const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;',
        '''const bool padding_in_window = begin < end && last + 1 == begin;
        const size_t padding = last < n_expert - 1 && !padding_in_window ? std::min<size_t>(expert_size, 512) : 0;''')
    s=replace(s,'            lctx->moe_cache->prefetch_next(backend, src, st.used);','''            lctx->moe_cache->join_window(backend);
            lctx->moe_cache->prefetch_next(backend, src, st.used);''')
    m[c]=s
    return m
if __name__=='__main__':make('parallel',edit(old))
