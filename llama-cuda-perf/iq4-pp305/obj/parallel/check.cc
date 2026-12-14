#include <bits/stdc++.h>
using namespace std;
int main() {
    mt19937 rng(1337);
    constexpr int64_t n_expert=256;
    constexpr size_t expert_size=1024;
    struct {vector<bool> used;} st;
    st.used.resize(n_expert);
    for (int t=0;t<160000;++t) {
        bool copied[256]={},resident[256]={},padded[256]={};
        int begin=rng()%256, last=begin+1+rng()%(256-begin), count=last-begin;
        for (int j=0;j<256;j++) {
            st.used[j]=(int)(rng()%100)<t%102;
            resident[j]=rng()%5==0;
        }
    if (last < n_expert && st.used[last - 1] && !st.used[last]) {
        --count;
    }

        const int end = begin + count;
        for (int j=begin;j<end;j++) copied[j]=padded[j]=true;
        auto cached=[&](int j,int last) {
            int k=j;
            while (k<=last && resident[k]) {
                assert(k<begin || k>=end);
                copied[k++]=true;
            }
            return k-j;
        };
        auto upload=[&](size_t off,size_t size) {
            assert(off+size<=256*expert_size);
            assert(begin==end || off+size<=begin*expert_size || off>=end*expert_size);
            for (size_t pos=off;pos<off+size;pos+=expert_size) {
                padded[pos/expert_size]=true;
                if (pos+expert_size<=off+size)copied[pos/expert_size]=true;
            }
        };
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
            const int64_t n = cached(e,last);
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
        const bool padding_in_window = begin < end && last + 1 == begin;
        const size_t padding = last < n_expert - 1 && !padding_in_window ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && true) {
            upload(offset, size);
        }

        first = last + 1;
    }


        for (int j=0;j<256;j++) if (st.used[j]) {
            assert(copied[j]);
            if (j<255 && !st.used[j+1]) assert(padded[j+1]);
        }
    }
    puts("160000 random masks and windows preserve every expert and padding, with disjoint writes.");
}
