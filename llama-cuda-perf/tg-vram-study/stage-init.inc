        const char * setting = std::getenv("LLAMA_MOE_PREFETCH_MIB");
        if (!no_alloc && !reader && devices.size() == 1 && setting && !pins.empty()) {
            const auto dev = ggml_backend_get_device(devices[0].backend);
            const auto reg = ggml_backend_dev_backend_reg(dev);
            const unsigned long mib = std::strtoul(setting, nullptr, 10);
            if (reg && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && mib > 0 && mib <= 64) {
                stage_start.reset(ggml_backend_event_new(dev));
                stage_stream.reset(ggml_backend_dev_init(dev, nullptr));
                if (stage_start && stage_stream) {
                    stage_ctx = init_ctx(2);
                    stage_capacity = mib*1024*1024;
                    stage_buffer.reset(ggml_backend_buft_alloc_buffer(devices[0].buft, stage_capacity));
                }
            }
        }
