from window import *
def timed(m):
    s=m[f]
    s=change(s,'    size_t stage_first = 0;', '''    size_t stage_first = 0;
    struct sample {int il,n,h,c,up; int64_t at;};
    std::vector<sample> measure;''')
    s=change(s,'            write_trace(il, n_used);','''            measure.push_back({il,(int)n_tokens,0,0,0,ggml_time_us()});
            write_trace(il, n_used);''')
    s=change(s,'        st.hits   += n_hit;', '''        if (trace) {
            auto & mark=measure.back();
            mark.h=n_hit; mark.c=cpu.size(); mark.up=fills.size();
        }
        st.hits   += n_hit;''')
    s=change(s,'    void log_stats() const {','''    void log_stats() const {
        if (trace && !measure.empty()) {
            for (size_t i=1;i<measure.size();++i) {
                const auto & d=measure[i-1];
                LLAMA_LOG_INFO("route-latency %d %d %d %d %d %lld\\n",d.il,d.n,d.h,d.c,d.up,(long long)(measure[i].at-d.at));
            }
        }''')
    return {**m,f:s}
if __name__=='__main__':make('clocked',timed(window(base)))
