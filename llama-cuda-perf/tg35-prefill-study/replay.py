"""Estimate the value of early cache seeding with the same expert memory budget."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from itertools import product

study = Path(__file__).resolve().parent
lab = study.parent
spec = spec_from_file_location("moe_tune", lab / "source/scripts/moe-cache-tune.py")
sim = module_from_spec(spec)
spec.loader.exec_module(sim)

def rough_time_ms(upload, cpu):
    # Calibrated proxy for relative weight traffic, without GPU kernel time or
    # overlap. A pinned transfer is not an independent critical-path interval.
    return 1000*(upload/8.61 + cpu/23.5)

def route_sets(trace):
    n_layer, _, _, records = trace
    split = sim.trace_tokens(trace)-191
    token = 0
    first = min(il for il,_,_ in records)
    prompt = [list() for _ in range(n_layer)]
    decode = []
    for layer,used,ids in records:
        if layer == first:
            token += len(ids)//used
        if token <= split:
            prompt[layer].extend(ids)
        else:
            assert len(ids)==used
            decode.append((layer,used,ids))
    assert any(len(routes) > 512 for routes in prompt), "prefill trace did not cover a large ubatch"
    return split,prompt,decode

def seeded_replay(trace, split, prompt, cfg):
    n_layer, used, groups, rows=trace
    n_zero=min(used,64)
    share_q=round(sim.f32(0.9)*65536)
    group_slots=[sim.n_slots_of(g,896,n_zero,used) for g in groups]
    group_of={il:i for i,g in enumerate(groups) for il in g.layers}
    placements=[sim.ClassLRU(g.layers,g.n_expert,n) for g,n in zip(groups,group_slots)]

    if cfg:
        mode,lookback,fraction,protect_for=cfg
        seeded=[{} for _ in groups]
        for ig,g in enumerate(groups):
            limit=int(group_slots[ig]*fraction)
            scores = [(n, il, expert)
                      for il in g.layers for expert,n in Counter(prompt[il][-lookback*used:]).items()]
            for order,(_,il,e) in enumerate(sorted(scores,reverse=True)[:limit]):
                seeded[ig][il*g.n_expert+e]=order
    first=min(group_of)
    token = 0
    phase = False
    acct=[0]*n_layer
    cpu=upload=seed_bytes=0

    for il,n_used,ids in rows:
        ntok=len(ids)//n_used
        if il==first:
            token+=ntok
        ig=group_of[il]
        cache=placements[ig]
        group=groups[ig]
        if token>split and not phase:
            phase=True
            if cfg:
                # The events that seeded the GPU are distinct from generation.
                # Charge them once, even if the eventual implementation copies
                # from the prefilling GPU buffer rather than the host.
                for i, g in enumerate(groups):
                    old = placements[i]
                    if mode == "replace":
                        fresh = sim.ClassLRU(g.layers,g.n_expert,group_slots[i])
                        fresh.clock.update(old.clock)
                        fresh.last_use.update(old.last_use)
                        fresh.crf.update(old.crf)
                        placements[i] = fresh
                    else:
                        # Keep the existing cache and evict only to admit a
                        # popular expert not already stored. Seed choices that
                        # already reside in the cache do not incur copies.
                        fresh = old
                    ranked = sorted(
                        range(fresh.n_slots),
                        key=lambda slot: eviction_rank(fresh,slot),
                        reverse=True,
                    )
                    evictable = iter(slot for slot in ranked if fresh.key_of[slot] not in seeded[i])
                    for key in seeded[i]:
                        layer,expert=divmod(key,g.n_expert)
                        slot = fresh.slot_map[layer][expert]
                        if slot < fresh.n_slots:
                            continue
                        slot = next(evictable)
                        old_key = fresh.key_of[slot]
                        if old_key < 0:
                            fresh.n_filled += 1
                        else:
                            old_layer,old_expert = divmod(old_key,g.n_expert)
                            fresh.slot_map[old_layer][old_expert] = fresh.n_slots
                        fresh.crf[key]=max(2.0,fresh.crf.get(key,0.0))
                        fresh.last_use[key]=fresh.clock[layer]
                        fresh.key_of[slot]=key
                        fresh.slot_map[layer][expert]=slot
                        fresh.move(slot,fresh.class_of(key))
                        seed_bytes+=g.expert_bytes
                cache=placements[ig]
        if ntok>sim.MAX_BATCH or min(ntok*n_used,group.n_expert)>cache.n_slots:
            if phase:
                cpu+=len(set(ids))*group.expert_bytes
            continue

        def n_cpu(misses):
            value=misses*(share_q if cache.n_filled==cache.n_slots else 0)+acct[il]
            acct[il]=value&0xffff
            return value>>16

        if cfg and phase and token-split<=protect_for:
            def victim(layer):
                old=None
                for c in range(cache.N_CLASS):
                    s=cache.head[c]
                    while s>=0:
                        key=cache.key_of[s]
                        if not cache.is_selected(layer,key) and key not in seeded[ig]:
                            if key<0:
                                return s
                            key_layer=key//cache.n_expert
                            score=(cache.clock[key_layer]-cache.last_use[key])/(2**c)
                            if old is None or score>old[0]:
                                old=score,s
                            break
                        s=cache.next[s]
                return old[1] if old else sim.ClassLRU.victim(cache,layer)
            cache.victim=victim
        elif "victim" in cache.__dict__:
            del cache.victim
        n_up,n_cpu_done=cache.plan(il,ids,n_used,n_zero,n_cpu)
        if phase:
            upload+=n_up*group.expert_bytes
            cpu+=n_cpu_done*group.expert_bytes
    return upload/(191*2**30), cpu/(191*2**30), seed_bytes/(191*2**30)

def eviction_rank(cache, slot):
    key = cache.key_of[slot]
    if key < 0:
        return float("inf")
    layer = key // cache.n_expert
    return (cache.clock[layer]-cache.last_use[key])/(2**cache.list_of[slot])

for path in sys.argv[1:]:
    trace=sim.read_trace(path)
    total,prompt,decode=route_sets(trace)
    covered = sum(len(routes) > 512 for routes in prompt)
    cache_layers = sum(len(group.layers) for group in trace[2])
    print(f"{Path(path).stem}: {total} prefill/warm tokens, {len(decode)} decode layer calls.")
    print(f"Large-ubatch routes available for {covered}/{cache_layers} cache layers.")
    stock=seeded_replay(trace,total,prompt,None)
    a,b=sim.replay(trace,896,0.9,total)
    assert abs(a-stock[0]) < 1e-12 and abs(b-stock[1]) < 1e-12
    print(f"Stock H2D {stock[0]:.4f}, CPU {stock[1]:.4f} GiB/tok")
    score=rough_time_ms(*stock[:2])
    modes = (
        ("replace", (32,128,512,2048), (0.25,0.5,0.75,1.0)),
        ("merge", (16,32,128,512,2048), (0.0625,0.125,0.25,0.5,0.75,1.0)),
    )
    for mode, lookbacks, fractions in modes:
        trials = []
        for lookback, fraction, protect in product(lookbacks, fractions, (0,32,96)):
            cfg = mode, lookback, fraction, protect
            up,cpu,seed = seeded_replay(trace,total,prompt,cfg)
            value = rough_time_ms(up+seed,cpu)
            trials.append((value/score-1,cfg[1:],up,cpu,seed))
        print(f"{mode}: {len(trials)} configurations. Lower estimated traffic time is better.")
        for change,cfg,up,cpu,seed in sorted(trials)[:5]:
            print(f"  {cfg}: traffic proxy {change:+.2%}; H2D {up:.4f}+{seed:.4f} seed; CPU {cpu:.4f}")
