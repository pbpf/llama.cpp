"""Create only the host cache overlay in the independent build directory."""
from pathlib import Path
import difflib,sys
src=Path('reference/src/llama-moe-cache.cpp')
orig=s=src.read_text()
def change(find,rep):
    global s
    assert s.count(find)==1,find
    s=s.replace(find,rep)

change('    int32_t n_filled = 0;','    bool adaptive = false;\n    int32_t n_filled = 0;')
change('    // an unused key gets 1', '''    // Track changes in decode traffic faster than the default host/device policy.
    static float decode_decay(int64_t age) {
        return std::exp2(-age/48.0f);
    }

    // an unused key gets 1''')
change('        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);',
'''        const int64_t age = clock[il] - last_use[key];
        crf[key]      = std::fma(crf[key], adaptive ? decode_decay(age) : decay(age), 1.0f);''')
change('    struct fill {', '''    // One transfer fits under the CPU work of a large miss set. For smaller sets, require a reuse advantage.
    bool decode_upload(int32_t il) const {
        const size_t count = misses.size();
        if (count >= 5) {
            return true;
        }
        if (count < 2) {
            return false;
        }
        const int32_t key = key_of[victim(il)];
        GGML_ASSERT(key >= 0);
        const float prior = crf[key]*decode_decay(clock[key_layer(key)] - last_use[key]);
        const float threshold = 0.9f*(5 - count)*prior;
        for (int32_t e : misses) {
            if (crf[make_key(il, e)] >= threshold) {
                return true;
            }
        }
        return false;
    }

    struct fill {''')
change('        const bool filter_admission =', '''        if (adaptive && n_tokens == 1 && n_used == 8 && n_zero >= n_used && n_filled == n_slots && admission_crf == 0.0f) {
            n_c = misses.size() - size_t(decode_upload(il));
        }
        const bool filter_admission =''')
change('        if (!g.lru.plan(il,', '''        static const bool adaptive = [] {
            const char * value = std::getenv("LLAMA_MOE_CACHE_ADAPTIVE");
            return value && std::strcmp(value, "1") == 0;
        }();
        g.lru.adaptive = adaptive && has_cpu && g.lru.n_expert == 256 && n_used == 8 &&
                         cpu_share_q > 0 && cpu_share_q < 65536 && admission_min == 0.0f;
        if (!g.lru.plan(il,''')
if sys.argv[1]=='8':
    s=s.replace('48.0f','24.0f').replace('0.9f*(5 - count)','1.25f*(5 - count)')
else:
    assert sys.argv[1]=='7'
Path('llama-moe-cache.cpp').write_text(s)
Path('adaptive.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),'a/src/llama-moe-cache.cpp','b/src/llama-moe-cache.cpp')))
Path('actual-policy.inc').write_text(s[s.index('struct moe_cache_lru {'):s.index('using llama_moe_cache_scales')])
