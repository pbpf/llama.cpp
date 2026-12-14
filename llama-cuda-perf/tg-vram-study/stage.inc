    // The upload stream owns the staging buffer until the copy to the compute stream.
    ggml_backend_buffer_ptr stage_buffer;
    ggml_backend_ptr stage_stream;
    ggml_backend_event_ptr stage_start;
    ggml_context_ptr stage_ctx;
    ggml_tensor * stage_view = nullptr;
    const ggml_tensor * stage_weight = nullptr;
    size_t stage_capacity = 0;
    size_t staged_bytes = 0;
