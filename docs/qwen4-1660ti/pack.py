from pathlib import Path
def edit(p,rs):
 s=p.read_text()
 for k,v in rs:
  assert s.count(k)==1,(k,s.count(k))
  s=s.replace(k,v)
 p.write_text(s)
root=Path('fusion/src')
edit(root/'llama-moe-cache.h',[('ggml_tensor * dst, int64_t & begin);','ggml_tensor * dst, int64_t & begin, uint16_t * packed);')])
edit(root/'llama-context.cpp',[
('    int64_t end = prefetch ? lctx->moe_cache->take_window(backend, src, dst, begin) : 0;', '''    // 256-expert projections only. The run lengths are valid just for this destination.
    uint16_t packed[256] = {};
    int64_t end = prefetch ? lctx->moe_cache->take_window(backend, src, dst, begin, packed) : 0;'''),
('            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);','''            const int64_t n = n_expert == 256 && packed[e] ?
                std::min<int64_t>(packed[e], last - e + 1) : lctx->moe_cache->copy_experts(backend, src, dst, e, last);''')])
edit(root/'llama-moe-cache.cpp',[
('    ggml_backend_event_ptr stage_start;', '''    ggml_backend_event_ptr stage_start;
    ggml_backend_event_ptr stage_ready;
    struct stage_run { size_t start, count; };
    std::vector<stage_run> stage_runs;
    int pack_runs = 0;'''),
('                    stage_ctx = init_ctx(2);','''                    if (const char * limit = std::getenv("LLAMA_MOE_PACK_RUNS")) {
                        pack_runs = std::clamp(std::atoi(limit), 0, 128);
                    }
                    if (pack_runs > 0) {
                        stage_ready.reset(ggml_backend_event_new(dev));
                        if (!stage_ready) {
                            pack_runs = 0;
                        }
                    }
                    stage_ctx = init_ctx(2 + 2*pack_runs);'''),
('ggml_tensor * dst, int64_t & begin) {','ggml_tensor * dst, int64_t & begin, uint16_t * packed) {'),
('    // The CUDA copy orders both streams, including the next write to the staging buffer.', '''    if (!p.stage_runs.empty()) {
        // One dependency per projection. All D2D reads run on the compute
        // stream before stage_start can permit a new write to the buffer.
        GGML_ASSERT(dst->ne[2] == 256);
        ggml_backend_event_wait(backend, p.stage_ready.get());
        size_t offset = 0;
        for (const auto & run : p.stage_runs) {
            auto * source = ggml_view_3d(p.stage_ctx.get(), p.stage_view, w->ne[0], w->ne[1],
                    run.count, w->nb[1], w->nb[2], offset*w->nb[2]);
            auto * target = ggml_view_3d(p.stage_ctx.get(), dst, w->ne[0], w->ne[1],
                    run.count, w->nb[1], w->nb[2], run.start*w->nb[2]);
            ggml_backend_view_init(source);
            ggml_backend_view_init(target);
            ggml_backend_tensor_copy_async(backend, backend, source, target);
            for (size_t i = 0; i < run.count; ++i) {
                packed[run.start + i] = (uint16_t) (run.count - i);
            }
            offset += run.count;
        }
        p.staged_bytes += offset*w->nb[2];
        return 0;
    }

    // The CUDA copy orders both streams, including the next write to the staging buffer.'''),
('    p.stage_weight = nullptr;\n    ggml_reset(p.stage_ctx.get());','''    p.stage_weight = nullptr;
    p.stage_runs.clear();
    ggml_reset(p.stage_ctx.get());'''),
('        int score = 0, best = -1;', '''        if (p.pack_runs) {
            // Pack only selected host experts. Favor long runs to reduce
            // transfer count, keeping the IDs and arithmetic order unchanged.
            for (size_t i = 0; i < used.size();) {
                if (!host(i)) {
                    ++i;
                    continue;
                }
                const size_t first = i++;
                while (i < used.size() && host(i)) {
                    ++i;
                }
                p.stage_runs.push_back({first, i - first});
            }
            if (p.stage_runs.empty()) {
                return;
            }
            std::sort(p.stage_runs.begin(), p.stage_runs.end(), [](auto a, auto b) {
                return a.count != b.count ? a.count > b.count : a.start < b.start;
            });
            size_t nr = 0, total = 0;
            for (auto & run : p.stage_runs) {
                if (nr == (size_t) p.pack_runs || total == n) {
                    break;
                }
                run.count = std::min(n - total, run.count);
                total += run.count;
                ++nr;
            }
            p.stage_runs.resize(nr);
            std::sort(p.stage_runs.begin(), p.stage_runs.end(), [](auto a, auto b) { return a.start < b.start; });
            ggml_backend_event_record(p.stage_start.get(), backend);
            ggml_backend_event_wait(p.stage_stream.get(), p.stage_start.get());
            size_t offset = 0;
            for (const auto & run : p.stage_runs) {
                ggml_backend_tensor_set_async(p.stage_stream.get(), p.stage_view,
                        (const uint8_t *) src->data + run.start*src->nb[2], offset, run.count*src->nb[2]);
                offset += run.count*src->nb[2];
            }
            ggml_backend_event_record(p.stage_ready.get(), p.stage_stream.get());
            p.stage_weight = src;
            return;
        }
        int score = 0, best = -1;'''),
('        const int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));','''        int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));
        if (const char * layers_env = std::getenv("LLAMA_MOE_BORROW_LAYERS")) {
            const int32_t count = std::atoi(layers_env);
            if (count > 0 && n_move > 0) {
                n_move = std::min(count, n_layers - n_keep);
            }
        }''')])
edit(root/'models/qwen4exp.cpp',[('''        return 4;
    }

    ggml_tensor * k_idxs''','''        static const uint32_t group = [] {
            const char * value = std::getenv("QWEN4_PP_GROUP");
            const int requested = value ? std::atoi(value) : 4;
            return requested == 1 || requested == 2 ? requested : 4;
        }();
        return group;
    }

    ggml_tensor * k_idxs''')])
