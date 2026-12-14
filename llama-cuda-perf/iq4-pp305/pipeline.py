from build import *
h='llama-moe-cache.h';f='llama-moe-cache.cpp';c='llama-context.cpp'
old=lab/'iq4-policy/obj/guard'
def replace(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
def modify():
    m={k:(old/k).read_text() for k in [h,f,c]}
    s=m[f]
    s=replace(s,'        int32_t ig = -1;                    // -1 if the layer is not cached','''        int32_t ig = -1;                    // -1 if the layer is not cached
        std::vector<bool> latest_gate;       // prefetch placement hint only''')
    s=replace(s,'''    const auto & weights = p.layers[it->second.il].experts;
    const size_t next = it->second.ip + 1;
    if (next >= weights.size()) {
        return;
    }
    const ggml_tensor * src = weights[next];''','''    int32_t il = it->second.il;
    auto & layer = p.layers[il];
    const std::vector<bool> * hint = &used;
    if (it->second.ip == 0) {
        layer.latest_gate = used;
    }
    size_t next = it->second.ip + 1;
    if (next >= layer.experts.size()) {
        // Overlap the next gate upload with down and attention. The route from
        // the last prompt batch only chooses a window. The actual IDs are
        // still read and checked before using the prefetched weight.
        if (layer.experts.size() != 3 || (size_t) il + 1 >= p.layers.size()) {
            return;
        }
        ++il;
        const auto & following = p.layers[il];
        if (following.ig != layer.ig || following.experts.size() != 3 || following.latest_gate.size() != 256) {
            return;
        }
        next = 0;
        hint = &following.latest_gate;
    }
    const ggml_tensor * src = p.layers[il].experts[next];''')
    s=replace(s,'''    if (used.size() == (size_t) src->ne[2]) {
        const auto & layer = p.layers[it->second.il];
        const auto & group = p.groups[layer.ig];
        const int32_t * slots = group.dev.dev_newer ? nullptr : group.lru.slot_map[it->second.il];''','''    if (hint->size() == (size_t) src->ne[2]) {
        const auto & group = p.groups[layer.ig];
        const int32_t * slots = group.dev.dev_newer ? nullptr : group.lru.slot_map[il];''')
    a=s.index('        auto host = [&](size_t e)')
    b=s.index('    // Start after the current weights',a)
    s=s[:a]+s[a:b].replace('used[','(*hint)[').replace('used.size()','hint->size()')+s[b:]
    m[f]=s
    return m
def make(name,mod):
    build(name,mod)
    work=here/'obj'/name
    delta=''
    for k,s in mod.items():
        x=(old/k).read_text()
        delta+=''.join(difflib.unified_diff(x.splitlines(True),s.splitlines(True),'a/src/'+k,'b/src/'+k))
    (work/'delta.patch').write_text(delta)
    (here/(name+'.patch')).write_bytes((work/'policy.patch').read_bytes()+(lab/'iq4-policy/obj/blend/cpu.patch').read_bytes())
    subprocess.run(['git','-C',str(src),'apply','--check',str(here/(name+'.patch'))],env=env,check=True)
if __name__=='__main__':make('pipe',modify())
