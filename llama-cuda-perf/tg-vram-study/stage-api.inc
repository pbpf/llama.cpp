int64_t llama_moe_cache::take_prefix(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst) {
    auto & p = *pimpl;
    if (!p.stage_weight || w != p.stage_weight || backend != p.devices[0].backend) {
        return 0;
    }
    p.stage_weight = nullptr;
    if (w->type != dst->type || !ggml_are_same_shape(w, dst) || !ggml_are_same_stride(w, dst) || !ggml_is_contiguous(dst)) {
        return 0;
    }

    // The CUDA copy orders both streams, including the next write to the staging buffer.
    const int64_t n = p.stage_view->ne[2];
    ggml_tensor * target = ggml_view_3d(p.stage_ctx.get(), dst, dst->ne[0], dst->ne[1], n, dst->nb[1], dst->nb[2], 0);
    ggml_backend_view_init(target);
    ggml_backend_tensor_copy_async(p.stage_stream.get(), backend, p.stage_view, target);
    p.staged_bytes += ggml_nbytes(target);
    return n;
}

void llama_moe_cache::prefetch_next(ggml_backend_t backend, const ggml_tensor * w) {
    auto & p = *pimpl;
    if (!p.stage_buffer || backend != p.devices[0].backend) {
        return;
    }
    const auto it = p.bindings.find(w);
    if (it == p.bindings.end()) {
        return;
    }
    const auto & weights = p.layers[it->second.il].experts;
    const size_t next = it->second.ip + 1;
    if (next >= weights.size()) {
        return;
    }
    const ggml_tensor * src = weights[next];
    if (!p.pins.has(src) || !ggml_is_contiguous(src) || src->ne[2] != 256 || src->ne[3] != 1 || !src->nb[2]) {
        return;
    }
    const size_t n = std::min<size_t>(p.stage_capacity/src->nb[2], src->ne[2]);
    if (n == 0 || n > ggml_nbytes(src)/src->nb[2]) {
        return;
    }

    p.stage_weight = nullptr;
    ggml_reset(p.stage_ctx.get());
    p.stage_view = ggml_new_tensor_3d(p.stage_ctx.get(), src->type, src->ne[0], src->ne[1], n);
    const size_t size = ggml_nbytes(p.stage_view);
    if (size != src->nb[2]*n || ggml_backend_buffer_get_alloc_size(p.stage_buffer.get(), p.stage_view) > p.stage_capacity ||
            ggml_backend_tensor_alloc(p.stage_buffer.get(), p.stage_view, ggml_backend_buffer_get_base(p.stage_buffer.get())) != GGML_STATUS_SUCCESS) {
        return;
    }

    // Start after the current weights arrive. The next projection can upload while this one runs.
    ggml_backend_event_record(p.stage_start.get(), backend);
    ggml_backend_event_wait(p.stage_stream.get(), p.stage_start.get());
    ggml_backend_tensor_set_async(p.stage_stream.get(), p.stage_view, src->data, 0, size);
    p.stage_weight = src;
}

