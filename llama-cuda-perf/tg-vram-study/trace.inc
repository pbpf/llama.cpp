    if (getenv("LLAMA_VRAM_DIAG")) {
        fprintf(stderr,"EV %p A %zu %zu %s %s %s %ld %ld %ld %ld\n", (void *)alloc, addr.offset, size, tensor->name, ggml_op_name(tensor->op), ggml_type_name(tensor->type), tensor->ne[0],tensor->ne[1],tensor->ne[2],tensor->ne[3]);
    }
