// Benchmark only. Always run the real sampler before selecting the continuation.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <chrono>
#include <string>
struct common_sampler;
struct llama_context;
using sample_fn = int32_t (*)(common_sampler *, llama_context *, int, bool);
static sample_fn resolve_sample() {
    auto name = "_Z21common_sampler_sampleP14common_samplerP13llama_contextib";
    auto f = (sample_fn) dlsym(RTLD_NEXT, name);
    if (!f) {
        void * h = dlopen("libllama-common.so.1", RTLD_NOLOAD | RTLD_NOW);
        if (h) f = (sample_fn) dlsym(h, name);
    }
    if (!f) std::abort();
    return f;
}
struct tape {
    FILE * in;
    FILE * out;
    FILE * times;
    char timebuf[32768];
    tape() {
        const char * file = std::getenv("TG_FIXED_INPUT");
        in = file ? std::fopen(file, "rb") : nullptr;
        out = std::fopen(std::getenv("TG_ACTUAL_SAMPLES"), "wb");
        times = std::fopen((std::string(std::getenv("TG_ACTUAL_SAMPLES"))+".times").c_str(),"wb");
        if (!times) std::abort();
        std::setvbuf(times,timebuf,_IOFBF,sizeof(timebuf));
        if (!out || (file && !in)) std::abort();
    }
    ~tape() {
        if (in) std::fclose(in);
        std::fclose(out);
        std::fclose(times);
    }
};
int32_t common_sampler_sample(common_sampler * s, llama_context * ctx, int i, bool first) {
    static const auto sample = resolve_sample();
    auto t = sample(s, ctx, i, first);
    static tape log;
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fwrite(&now, sizeof now, 1, log.times);
    if (std::fwrite(&t,sizeof t,1,log.out)!=1) std::abort();
    if (log.in && std::fread(&t,sizeof t,1,log.in)!=1) std::abort();
    return t;
}
