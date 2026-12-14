"""Build on the rank policy for MTP target calls containing two tokens."""
from pathlib import Path
import difflib
orig=Path('reference/src/llama-moe-cache.cpp').read_text()
single=Path('../tg-rank-study/llama-moe-cache.cpp').read_text()
s=single
def replace(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)
replace('    struct fill {','''    // A draft and the previous target token can select the same expert.
    // Reuse one transfer for both. Rank by the two routing lists and CRF.
    size_t pair_cpu_count(int32_t il, const int32_t * ids) {
        const size_t count = misses.size();
        if (count < 3) {
            return count;
        }
        float score[256];
        for (int32_t e : uniq) {
            score[e] = 0.0f;
        }
        size_t work = 0;
        for (int j = 0; j < 16; ++j) {
            const int32_t e = ids[j];
            score[e] += 1.0f + (7 - j%8)/7.0f;
            work += slot_map[il][e] >= n_slots;
        }
        for (int32_t e : misses) {
            score[e] *= crf[make_key(il, e)];
        }
        std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
            return score[a] != score[b] ? score[a] < score[b] : a < b;
        });
        const int32_t old = key_of[victim(il)];
        GGML_ASSERT(old >= 0);
        const float prior = crf[old]*decode_decay(clock[key_layer(old)] - last_use[old]);
        size_t upload = 0;
        if (work >= 6 || score[misses.back()] >= 2.4f*(6 - work)*prior) {
            upload = 1;
            if (work >= 11 && count >= 8 && score[misses[count - 2]] >= prior) {
                upload = 2;
            }
        }
        return count - upload;
    }

    struct fill {''')
replace('''        if (decode_split) {
            n_c = decode_cpu_count(il);
        }''','''        const bool pair_split = adaptive && n_tokens == 2 && n_used == 8 && n_zero >= n_used &&
                                n_filled == n_slots && admission_crf == 0.0f;
        if (decode_split) {
            n_c = decode_cpu_count(il);
        } else if (pair_split) {
            GGML_ASSERT(n_ids == 16 && n_expert == 256);
            n_c = pair_cpu_count(il, ids);
        }''')
replace('if (!decode_split && (n_c > 0 || filter_admission))','if (!decode_split && !pair_split && (n_c > 0 || filter_admission))')
flag='''        static const bool adaptive = [] {
            const char * value = std::getenv("LLAMA_MOE_CACHE_ADAPTIVE");
            return value && std::strcmp(value, "1") == 0;
        }();
'''
replace(flag,'')
replace('        ggml_backend_buffer_t staging = n_tokens == 1 ? devices[g.id].decode_staging.get() : nullptr;',flag+'''        const bool stage_pair = adaptive && n_tokens == 2 && has_cpu && g.lru.n_expert == 256 && n_used == 8 &&
                                cpu_share_q > 0 && cpu_share_q < 65536;
        ggml_backend_buffer_t staging = (n_tokens == 1 || stage_pair) ? devices[g.id].decode_staging.get() : nullptr;''')
Path('llama-moe-cache.cpp').write_text(s)
for name,base in [('adaptive.patch',orig),('pair-only.patch',single)]:
    Path(name).write_text(''.join(difflib.unified_diff(base.splitlines(True),s.splitlines(True),'a/src/llama-moe-cache.cpp','b/src/llama-moe-cache.cpp')))
Path('actual-policy.inc').write_text(s[s.index('struct moe_cache_lru {'):s.index('using llama_moe_cache_scales')])
