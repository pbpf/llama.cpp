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
        return std::exp2(-age/16.0f);
    }

    // an unused key gets 1''')
change('        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);',
'''        const int64_t age = clock[il] - last_use[key];
        crf[key]      = std::fma(crf[key], adaptive ? decode_decay(age) : decay(age), 1.0f);''')
change('    struct fill {', '''    // At most one upload can overlap CPU work on this host. Earlier IDs
    // have higher short-term reuse. Keep that signal separate from CRF.
    size_t decode_cpu_count(int32_t il) {
        const size_t count = misses.size();
        if (count < 2) {
            return count;
        }
        GGML_ASSERT(uniq.size() <= 8);
        const int32_t key = key_of[victim(il)];
        GGML_ASSERT(key >= 0);
        const float prior = crf[key]*decode_decay(clock[key_layer(key)] - last_use[key]);
        const float ratio = count >= 5 ? 0.825f : 2.4f*(5 - count);

        size_t best = 0;
        float highest = 0.0f;
        // misses is still in the order of uniq. Find each position just once.
        size_t pos = 0;
        for (size_t i = 0; i < count; ++i) {
            const int32_t e = misses[i];
            while (pos < uniq.size() && uniq[pos] != e) {
                ++pos;
            }
            GGML_ASSERT(pos < uniq.size());
            const float factor = 1.0f + (7 - pos)/7.0f;
            const float score = crf[make_key(il, e)]*factor;
            if (score > highest || (score == highest && e > misses[best])) {
                highest = score;
                best = i;
            }
            ++pos;
        }
        if (highest < ratio*prior) {
            return count;
        }
        std::swap(misses[best], misses.back());
        return count - 1;
    }

    struct fill {''')
change('        const bool filter_admission =', '''        const bool decode_split = adaptive && n_tokens == 1 && n_used == 8 && n_zero >= n_used &&
                                  n_filled == n_slots && admission_crf == 0.0f;
        if (decode_split) {
            n_c = decode_cpu_count(il);
        }
        const bool filter_admission =''')
change('        if (n_c > 0 || filter_admission) {', '        if (!decode_split && (n_c > 0 || filter_admission)) {')
change('''        if (n_c > 0) {
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);''','''        if (decode_split && n_c > 0) {
            // One token, distinct misses and at least n_used zero slots.
            GGML_ASSERT(n_ids == (size_t) n_used && n_c <= n_ids);
            for (size_t i = 0; i < n_c; ++i) {
                const int32_t e = misses[i];
                const int32_t slot = n_slots + (int32_t) i;
                slots[e] = slot;
                cpu.push_back({ e, slot });
            }
            misses.erase(misses.begin(), misses.begin() + n_c);
        } else if (n_c > 0) {
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);''')
change('        if (!g.lru.plan(il,', '''        static const bool adaptive = [] {
            const char * value = std::getenv("LLAMA_MOE_CACHE_ADAPTIVE");
            return value && std::strcmp(value, "1") == 0;
        }();
        g.lru.adaptive = adaptive && has_cpu && g.lru.n_expert == 256 && n_used == 8 &&
                         cpu_share_q > 0 && cpu_share_q < 65536 && admission_min == 0.0f;
        if (!g.lru.plan(il,''')
assert sys.argv[1]=='rank'
Path('llama-moe-cache.cpp').write_text(s)
Path('adaptive.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),'a/src/llama-moe-cache.cpp','b/src/llama-moe-cache.cpp')))
Path('actual-policy.inc').write_text(s[s.index('struct moe_cache_lru {'):s.index('using llama_moe_cache_scales')])
