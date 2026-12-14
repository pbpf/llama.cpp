from pathlib import Path
s=Path('reference/src/llama-moe-cache.cpp').read_text()
s=s[s.index('struct moe_cache_lru {'):s.index('using llama_moe_cache_scales')]
s=s.replace('decay(clock[il] - last_use[key])','std::exp2((last_use[key]-clock[il])/cfg.half)')
s=s.replace('std::ldexp((double) age, -c)','std::ldexp((double) age, -c*cfg.power)')
s=s.replace('size_t n_c = std::min(n_cpu(misses.size()), misses.size());','''size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (cfg.threshold && n_filled==n_slots && n_tokens==1 && !misses.empty()) {
            const int m = (int) misses.size();
            const int32_t evict = key_of[victim(il)];
            const float victim_score = crf[evict]*std::exp2((last_use[evict]-clock[key_layer(evict)])/cfg.half);
            float score=0;
            for(int e:misses)score=std::max(score,crf[make_key(il,e)]);
            const float bar = m>=cfg.threshold ? cfg.ratio : cfg.low;
            const bool load = m>=cfg.floor && score>=bar*victim_score && score>=cfg.min;
            n_c = m-int(load);
        }''')
Path('sim-policy.inc').write_text(s)
