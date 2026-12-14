#include <bits/stdc++.h>
using namespace std;
#define GGML_ASSERT(b) assert(b)
#define GGML_ABORT(s) abort()
struct Config {
    float decay, life, bonus, rank;
    int cut;
    float lo,hi;
} cfg;
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    bool adaptive = false;
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // Track changes in decode traffic faster than the default host/device policy.
    static float decode_decay(int64_t age) {
        return std::exp2(-age/12.0f);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        const int64_t age = clock[il] - last_use[key];
        crf[key]      = std::fma(crf[key], adaptive ? decode_decay(age) : decay(age), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            // In the adaptive host path compare the age and decayed heat in log2 space.
            // Only inspect the oldest unselected slot of each existing class.
            const double score = adaptive
                ? (double) age + (n_class - 1 - c)*4.0f
                : std::ldexp((double) age, -c);
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    // At most one upload can overlap CPU work on this host. Earlier IDs
    // have higher short-term reuse. Keep that signal separate from CRF.
    size_t decode_cpu_count(int32_t il) {
        const size_t count = misses.size();
        if (count < 3) {
            return count;
        }
        GGML_ASSERT(uniq.size() <= 8);
        const int32_t key = key_of[victim(il)];
        GGML_ASSERT(key >= 0);
        const float prior = crf[key]*decode_decay(clock[key_layer(key)] - last_use[key]);
        // A transfer is exposed at low miss counts. With three or four
        // misses admit only high-reuse candidates. Larger CPU batches
        // can hide an upload without displacing useful work.
        const float ratio = count >= 6 ? 0.75f : count == 5 ? 1.35f : 4.375f*(5 - count);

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
            const float factor = 1.0f + 2.5f*((7 - pos)/7.0f);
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

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, float admission_crf) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        const bool decode_split = adaptive && n_tokens == 1 && n_used == 8 && n_zero >= n_used &&
                                  n_filled == n_slots && admission_crf == 0.0f;
        if (decode_split) {
            n_c = decode_cpu_count(il);
        }
        const bool filter_admission = admission_crf > 0.0f && n_tokens == 1 && n_c < misses.size();
        if (!decode_split && (n_c > 0 || filter_admission)) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
        }
        if (filter_admission) {
            const int32_t incumbent = key_of[victim(il)];
            const float threshold = incumbent < 0 ? admission_crf :
                std::max(admission_crf, crf[incumbent]*decay(clock[key_layer(incumbent)] - last_use[incumbent]));
            while (n_c < misses.size() && crf[make_key(il, misses[n_c])] < threshold) {
                ++n_c;
            }
        }
        if (decode_split && n_c > 0) {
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
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};


struct Row { int fresh,tag,i,n; int id[256]; };
struct Stats {
    double hit=0, cpu=0, dma=0, us=0, n=0, n_calls=0;
    int loads=0;
    void update(int type,int h,int c,int u) {
        // Relative screening proxy, not a measurement. The penalty for a
        // single upload is larger for layers with few CPU experts.
        static double cost0[]={121,140,194,248,309,372,445,515,595};
        static double cost1[]={0,295,315,320,333,363,405,457,531};
        const int size[]={1703936};
        n+=h+c+u;hit+=h;cpu+=double(c)*size[type];dma+=double(u)*size[type];loads+=u;
        int m=c+u;
        us+=(u>1?max(cost0[c]+50.0,85.0+u*239.0):u==1?cost1[m]:cost0[m]);
        n_calls++;
    }
    void output() {
        if(!n){printf(" nan nan nan nan nan"); return;}
        printf(" %.5f %.5f %.5f %.5f %.5f",100.*hit/n,40*cpu/1e6/n_calls,40*dma/1e6/n_calls,40*us/1e3/n_calls,40*loads/n_calls);
    }
};
int main(int argc,char**argv) {
    ifstream in(argv[1],ios::binary);
    vector<Row> rows;
    Row row{};
    while(in.read((char*)&row,16)) {
        assert(row.n>0 && row.n<=256 && row.i>=0 && row.i<40);
        if(!in.read((char*)row.id,row.n*4))abort();
        rows.push_back(row);
    }
    assert(rows.size()>7600);
    vector<moe_cache_lru::fill> fills, cpu;
    int slot_map[40][256];
    uint32_t acc[40];
    while(cin>>cfg.decay>>cfg.life>>cfg.bonus>>cfg.rank>>cfg.cut>>cfg.lo>>cfg.hi) {
        moe_cache_lru c;
        Stats sts[5];
        for (const Row &r:rows) {
            if(r.fresh) {
                c={};
                fill_n(acc,40,0);
                c.init(41,256,atoi(argv[2]));
                for(int i=0;i<40;++i) {
                    c.slot_map[i]=slot_map[i];
                    fill_n(slot_map[i],256,c.n_slots);
                }
                c.adaptive=true;
            }
            int g=0;
            size_t hit=0;
            auto n_cpu=[&](size_t m) {
                uint64_t a=(c.n_filled==c.n_slots?58982:0)*m+acc[r.i];
                acc[r.i]=a&65535;
                return size_t(a>>16);
            };
            bool ok=c.plan(r.i,r.id,r.n,r.n/8,8,8,n_cpu,fills,cpu,hit,0);
            assert(ok);
            fprintf(stderr,"%d %d %d %zu %zu %zu\n",r.tag,r.i,r.n,hit,cpu.size(),fills.size());
            if(r.tag<0)continue;
            assert(hit+fills.size()+cpu.size()==8);
            sts[r.tag].update(g,hit,cpu.size(),fills.size());
            sts[4].update(g,hit,cpu.size(),fills.size());
            if(argc>3){
                fprintf(stderr,"%d %d %zu %zu %zu\n",r.tag,r.i,hit,cpu.size(),fills.size());
                for(int k=0;k<8;k++){
                    int s=slot_map[r.i][r.id[k]];
                    if(s<c.n_slots)assert(c.key_of[s]==r.i*256+r.id[k]);
                    else assert(std::count_if(cpu.begin(),cpu.end(),[&](auto f){return f.expert==r.id[k];})==1);
                }
            }
        }
        printf("%.3f %.3f %.3f %.3f %d %.3f %.3f",cfg.decay,cfg.life,cfg.bonus,cfg.rank,cfg.cut,cfg.lo,cfg.hi);
        for(auto &s:sts)s.output();
        puts("");
    }
}
