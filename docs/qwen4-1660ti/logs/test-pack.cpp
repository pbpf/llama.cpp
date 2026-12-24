#include <bits/stdc++.h>
using namespace std;
int main(){
  mt19937 rng(1337);
  constexpr int64_t n_expert=256;
  constexpr size_t expert_size=1024;
  struct {vector<bool> used;} st;
  st.used.resize(n_expert);
  for(int t=0;t<120000;++t){
    bool copied[256]={},resident[256]={},padded[256]={};
    int a=rng()%256, b=a+rng()%(257-a);
    if(t%8==0)a=0;
    if(t%11==0)b=256;
    for(int j=0;j<256;j++){
      st.used[j]=(int)(rng()%100)<t%102;
      resident[j]=rng()%5==0;
      if(t%2==0 && j>=a && j<b)copied[j]=padded[j]=true;
    }
    auto copy=[&](int j,int last){int k=j;while(k<=last&&resident[k])copied[k++]=true;return k-j;};
    auto upload=[&](size_t off,size_t size){
      assert(off+size<=256*expert_size);
      for(size_t pos=off;pos<off+size;pos+=expert_size){
        padded[pos/expert_size]=true;
        if(pos+expert_size<=off+size)copied[pos/expert_size]=true;
      }
    };
    uint16_t packed[256]={};
    int64_t begin = 0, end=0;
    if(t%2==1){
      auto used=st.used;
      for(int j=0;j<256;++j) if(rng()%20==0) used[j]=!used[j];
      auto host=[&](int j){return used[j]&&!resident[j];};
      struct run {size_t start,count;};
      struct {vector<run> stage_runs;int pack_runs;} p;
      p.pack_runs = rng()%128+1;
      size_t n=1+rng()%128;
      auto select_runs=[&](){
            // Pack only selected host experts. Favor long runs to reduce
            // transfer count, keeping the IDs and arithmetic order unchanged.
            for (size_t i = 0; i < used.size();) {
                if (!host(i)) {
                    ++i;
                    continue;
                }
                const size_t first = i++;
                while (i < used.size() && host(i)) {
                    ++i;
                }
                p.stage_runs.push_back({first, i - first});
            }
            if (p.stage_runs.empty()) {
                return;
            }
            std::sort(p.stage_runs.begin(), p.stage_runs.end(), [](auto a, auto b) {
                return a.count != b.count ? a.count > b.count : a.start < b.start;
            });
            size_t nr = 0, total = 0;
            for (auto & run : p.stage_runs) {
                if (nr == (size_t) p.pack_runs || total == n) {
                    break;
                }
                run.count = std::min(n - total, run.count);
                total += run.count;
                ++nr;
            }
            p.stage_runs.resize(nr);
            std::sort(p.stage_runs.begin(), p.stage_runs.end(), [](auto a, auto b) { return a.start < b.start; });

      };
      select_runs();
      int nbytes=0;
      for(auto &r:p.stage_runs){
        assert(r.start+r.count<=256 && r.count>0);
        for(size_t i=0;i<r.count;i++){
          const auto j=r.start+i;
          assert(!packed[j] && host(j));
          packed[j]=r.count-i;copied[j]=padded[j]=true;nbytes++;
        }
      }
      assert(nbytes<=int(n));
    }else{begin=a;end=b;}
    // Keep the MMQ padding copy when the window ends a run of selected experts.
    if (end > begin && end < n_expert && st.used[end - 1] && !st.used[end]) {
        --end;
    }
    for (int64_t first = 0; first < n_expert; ) {
        if (first == begin && begin < end) {
            first = end;
            continue;
        }
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && (last + 1 != begin || begin == end) && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last; ) {
            const int64_t n = n_expert == 256 && packed[e] ?
                std::min<int64_t>(packed[e], last - e + 1) : copy(e,last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && true) {
                upload(next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && true) {
            upload(offset, size);
        }

        first = last + 1;
    }

    for(int j=0;j<256;++j)if(st.used[j]){
      assert(copied[j]);
      if(j<255&&!st.used[j+1])assert(padded[j+1]);
    }
  }
  cout<<"120000 random windows, routing masks, cache runs and trailing MMQ padding checked"<<endl;
}