from variants import *
header='llama-moe-cache.h'
context='llama-context.cpp'
def change(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
def window(source):
    h=(src/'src'/header).read_text()
    c=(src/'src'/context).read_text()
    def api(z):
        z=change(z,'take_prefix(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst)','take_window(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t & begin)')
        return change(z,'prefetch_next(ggml_backend_t backend, const ggml_tensor * w)','prefetch_next(ggml_backend_t backend, const ggml_tensor * w, const std::vector<bool> & used)')
    h=api(h)
    s=api(source)
    s=change(s,'    size_t stage_capacity = 0;', '''    size_t stage_capacity = 0;
    size_t stage_first = 0;''')
    s=change(s,'dst->nb[2], 0);\n    ggml_backend_view_init(target);','''dst->nb[2], p.stage_first*dst->nb[2]);
    ggml_backend_view_init(target);''')
    s=change(s,'p.staged_bytes += ggml_nbytes(target);\n    return n;', '''p.staged_bytes += ggml_nbytes(target);
    begin = p.stage_first;
    return begin + n;''')
    s=change(s,'    // Start after the current weights arrive.', '''    // Hide the most host traffic behind the preceding projection. Only the
    // placement is predictive. Copy every weight in the chosen range, so a
    // change of routing between projections cannot leave an expert stale.
    p.stage_first = 0;
    if (used.size() == (size_t) src->ne[2]) {
        const auto & layer = p.layers[it->second.il];
        const auto & group = p.groups[layer.ig];
        const int32_t * slots = group.dev.dev_newer ? nullptr : group.lru.slot_map[it->second.il];
        auto host = [&](size_t e) {
            return used[e] && (!slots || slots[e] >= group.n_slots) ? 1 : 0;
        };
        int score = 0, best = -1;
        for (size_t i = 0; i < used.size(); ++i) {
            score += host(i);
            if (i >= n) {
                score -= host(i - n);
            }
            // The normal path will re-copy a trailing expert to provide MMQ padding.
            const int useful = score - (i + 1 < used.size() && !used[i + 1] ? host(i) : 0);
            if (i + 1 >= n && useful > best) {
                p.stage_first = i + 1 - n;
                best = useful;
            }
        }
    }

    // Start after the current weights arrive.''')
    s=change(s,'p.stage_view, src->data, 0, size);','p.stage_view, (const uint8_t *) src->data + p.stage_first*src->nb[2], 0, size);')
    i=c.index('    int64_t prefix = prefetch ?')
    j=c.index('        if (!st.used[first])',i)
    c=c[:i]+'''    int64_t begin = 0;
    int64_t end = prefetch ? lctx->moe_cache->take_window(backend, src, dst, begin) : 0;
    // Keep the MMQ padding copy when the window ends a run of selected experts.
    if (end > begin && end < n_expert && st.used[end - 1] && !st.used[end]) {
        --end;
    }
    for (int64_t first = 0; first < n_expert; ) {
        if (first == begin && begin < end) {
            first = end;
            continue;
        }
'''+c[j:]
    c=change(c,'while (last + 1 < n_expert && st.used[last + 1])','while (last + 1 < n_expert && (last + 1 != begin || begin == end) && st.used[last + 1])')
    c=change(c,'moe_cache->prefetch_next(backend, src);','moe_cache->prefetch_next(backend, src, st.used);')
    return {f:s,header:h,context:c}
if __name__=='__main__':
    for name in sys.argv[1:] or ['blend']:
        make('win'+name,window(base if name=='blend' else modify(variants[name])))
