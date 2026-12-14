# Autoresearch dashboard - Qwen4-35B-A3B, GPU path, 131k ctx

Judge: direct `llama-server -c 131072 -fa on -ctk/ctv q8_0`, 440-token prompt, 192 tokens out.
Primary = tg without speculation. Repeatability +/-0.05 t/s on an idle desktop.

## Leaderboard (tg t/s, nospec, clocks locked, three interleaved pairs)

| # | config | tg | delta | pp |
|---|--------|----:|------:|---:|
| 1 | **v1.1.1 stock** | **23.84-24.08 (mean 23.98)** | **+2.1% vs v1.0** | 132 |
| 2 | v1.0 stock | 23.47-23.51 (mean 23.49) | - | 132 |
| 3 | v1.1.1 ctk/ctv q4_0, ncmoe 39 | 23.05* | +0.5%* | 134 |
| 4 | v1.1.1 -ub 128 | 22.96* | +0.1%* | 82 |
| 5 | v1.1.1 GRAPH_OPT=1 | 22.88* | -0.2%* | 133 |
| 6 | v1.1.1 LTO | 22.87* | -0.3%* | 133 |
| 7 | v1.1.1 FORCE_MMQ | 22.80* | -0.6%* | 133 |

`*` measured before the RPATH fix, i.e. with v1.0 libraries loaded. Direction (all neutral) still holds
because those knobs were compared against a v1.0-library baseline, but do not quote the absolute values.
Threads: 6 -> 22.03*, 8 -> 23.0*, 12 -> 19.03*.

Corrected reference, 131k ctx, 440-token prompt, 192 tokens out:

| build | tg nospec | pp | tg ngram tuned |
|-------|----------:|----:|---------------:|
| v1.0  | 23.49 | 132 | 26.61-26.68 |
| v1.1.1 | 23.98 | 132 | 23.98 (0 drafts) |

## Production shape (ngram-mod speculation), same model/context

| config | v1.0 tg | v1.1.1 tg | note |
|--------|--------:|----------:|------|
| stock defaults (n_match 24, n_max 64, n_min 48) | 20.52-20.89 | 19.7* | drafts 165, 36% accepted |
| n_match 16, n_max 8, n_min 0 | **26.61-26.68** | 23.98 | v1.0: 67 drafts, 92% accepted; v1.1.1: 0 drafts |
| n_match 12, n_max 6, n_min 0 | 27.07 | - | drafts 75, 84% accepted |
| no speculation | 23.49 | 23.98 | what the web UI reports |

`*` contaminated measurement (v1.0 libs), kept only to show the direction.

v1.1.1's ngram-mod is dead: 158-190 draft calls per request, `result=0` every time, including a prompt
of four identical paragraphs. The lookup key includes the freshly sampled token, so it never matches
anything in the table it just built. Do not switch the production binary to v1.1.1 without patching
`common/speculative.cpp: draft_one`.

On novel text (Chinese essay prompt, nothing to copy) ngram makes no drafts and the tuned config is
neutral: 22.73 vs 22.65.

## Per-token budget at 131k

* 43.6 ms/token: ~33 ms GPU, ~11 ms CPU MoE (8 threads, 25%).
* GPU dense weights 2441.78 MiB/token -> 58 GB/s of 288 GB/s peak (20%).
* pp512 = 132 t/s, i.e. 3.8 ms/token; decode is 11x less efficient -> op-latency bound.
* ~125 non-view ops per layer, ~5000 kernels/token, ~8 us each; elementwise ops outnumber
  MUL_MAT 6:1. Fusion, not flags, is what would move this.
* KV q8_0 at 131k: 1703 MiB; peak VRAM 5211 of 5929 MiB.

## Verified dead ends

' FORCE_MMQ, LTO, CUDA graph on/off, GRAPH_OPT, GRAPH_CHUNK_SIZE, q4_0 KV, ubatch 128,
   threads 6/12, -ncmoe (no-op for this model), -ngl 39/40/41 (all slower).

## Open items

1. `-ncmoe` is a no-op for qwen4exp at 131k; expert tensors never move, so the 800 MiB freed by
   q4_0 KV cannot be spent on experts.
2. `llama-cli` aborts with `malloc(): corrupted top size` on v1.1.1 (`llama-bench` and
   `llama-server` are fine).
3. Router-mode measurement is unreliable when the router is started ad hoc: its child ends up
   pinned to CPU 0 (2.4x slower). Production router (long running) is fine.
