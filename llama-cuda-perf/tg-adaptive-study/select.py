from pathlib import Path
a=Path('reference/src/llama-moe-cache.cpp')
s=a.read_text()
def sub(before,after):
    global s
    assert s.count(before)==1
    s=s.replace(before,after)
sub('struct moe_cache_lru {','''static int decode_policy() {
    static const int mode = [] {
        const char * value = std::getenv("TG_POLICY");
        return value ? std::atoi(value) : 0;
    }();
    return mode;
}

struct moe_cache_lru {
    bool adaptive = false;''')
sub('decay(clock[il] - last_use[key])','adaptive ? std::exp2((last_use[key] - clock[il])/(decode_policy() == 8 ? 24.0f : 48.0f)) : decay(clock[il] - last_use[key])')
sub('        const bool filter_admission =', '''        if (adaptive && n_tokens == 1 && n_filled == n_slots && !misses.empty()) {
            const size_t m = misses.size();
            const int mode = decode_policy();
            const size_t threshold = 5;
            bool upload = m >= threshold;
            if (m >= 2 && m < 5) {
                const int32_t old = key_of[victim(il)];
                const float coef = mode == 7 ? 0.9f : mode == 8 ? 1.25f : 0.65f;
                const float bar = coef*(5-m)*crf[old]*std::exp2((last_use[old] - clock[key_layer(old)])/(mode == 8 ? 24.0f : 48.0f));
                for (int32_t e : misses) {
                    upload |= crf[make_key(il, e)] >= bar;
                }
            }
            n_c = m - size_t(upload);
        }
        const bool filter_admission =''')
sub('        if (!g.lru.plan(il,','''        g.lru.adaptive = decode_policy() && has_cpu && n_used == 8 && g.lru.n_expert == 256 && n_zero >= n_used;
        if (!g.lru.plan(il,''')
sub('        st.bytes  += bytes;', '''        st.bytes  += bytes;
        static FILE * log = []() -> FILE * {
            const char * path = std::getenv("TG_STATS");
            return path ? fopen(path, "wb") : nullptr;
        }();
        if (log) {
            const int64_t entry[] = { ggml_time_us(), il, n_tokens, (int64_t) n_hit, (int64_t) cpu.size(), (int64_t) fills.size(), (int64_t) bytes };
            fwrite(entry, sizeof(entry), 1, log);
        }''')
Path('select.cpp').write_text(s)
