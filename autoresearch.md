# Autoresearch: llama.cpp v1.1.1 vs v1.0 on Qwen4-35B-A3B (GPU path)

## Goal
Make llama.cpp **v1.1.1** (repo `~/Download/llama-111`, tag `v1.1.1` = commit `1579b02`)
clearly faster than the installed **v1.0** build (`/opt/llama/bin/*`, build 12359, commit `b1b770d`)
for the single model

    /opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   (qwen4exp, 41 blocks, 256 experts, 8 used, 32.76 GiB)

on the **GPU path** (`-ngl all` + experts on CPU). Portability and source edits are allowed.

## Measurement protocol (locked 2026-12-10)

The deployment runs `ctx-size = 131072`. That is the reference condition: the KV cache is
allocated for 131072 tokens (which caps how much fits in 6 GB VRAM), while the measured
sequence is short - exactly what the llama web UI reports.

* Judge = `speed-server.sh` (starts one `llama-server` with `-c 131072 -ctk q8_0 -ctv q8_0 -fa on`,
  sends a 440-token prompt, 192 generated tokens, reads `timings` from the response).
* Primary metric (fair, binary-to-binary): `tg` **without** speculative decoding.
* Secondary metric (production shape): `tg` with `--spec-type ngram-mod`.
* Preconditions: GPU clocks locked `1700,1700`, CPU governor `performance`,
  desktop apps idle, only one server at a time. Restore both at the end.
* Noise: about +/- 0.4 t/s (1.8%) run to run; a win must exceed ~0.5 t/s to count.
* VRAM ceiling: 5929 MiB; the 131k config peaks at 5211 MiB, so q8_0 KV at 131k leaves ~700 MiB.

Reference numbers (131k ctx, 440-token prompt, 192 tokens out, clocks locked, three runs each):

| build  | tg nospec            | pp  | tg ngram tuned (16/8/0) |
|--------|---------------------:|----:|------------------------:|
| v1.0   | 23.49 / 23.51 / 23.47 | 132 | 26.61 / 26.68           |
| v1.1.1 | 24.01 / 24.08 / 23.84 | 132 | 23.98, **zero drafts**  |

Tuned = `--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-max 8 --spec-ngram-mod-n-min 0`.

**Correction (2026-12-10 22:30).** Every number labelled "v1.1.1" before this line was measured with
**v1.0's libraries**: `~/.bashrc` exports `LD_LIBRARY_PATH=/opt/MATLAB/R2026b:/opt/llama/lib:...`, and
LD_LIBRARY_PATH beats the build tree's DT_RUNPATH, so `build-cuda/bin/llama-*` loaded
`/opt/llama/lib/libllama.so.1` (v1.0). The earlier "exact parity" was therefore v1.0 against v1.0.
The build tree is now relinked with `-Wl,--disable-new-dtags` (DT_RPATH wins over LD_LIBRARY_PATH);
all numbers above and below were re-measured after that fix.

## Findings

1. **v1.1.1 is 2.1% faster than v1.0 at 131k, no speculation.** 24.01 / 24.08 / 23.84 vs
   23.49 / 23.51 / 23.47, three interleaved pairs, clocks locked at 1700. v1.1.1 wins every pair by
   0.37-0.61 t/s. Small but reproducible; it is the only build-level win of the whole sweep.
2. **The stock ngram-mod defaults are harmful (v1.0).** `n_max 64 / n_min 48 / n_match 24` drafts 165
   tokens with 36% acceptance: 19.7-20.9 t/s, up to 13% below no speculation. Tuned values
   (`n_match 16, n_max 8, n_min 0`) give 26.6 t/s on copy-heavy work, i.e. +13% over nospec.
   On novel text (Chinese essay prompt) ngram finds no matches, dumps nothing, and the tuned config
   is neutral (22.73 vs 22.65).
2b. **v1.1.1's ngram-mod never drafts.** 158-190 calls per request, `result=0` in every one, even with
   a prompt made of four identical paragraphs and `n_match` 3/8/16. Cause: `draft_one` puts the
   freshly sampled token into the lookup key (`result[n-1] = dparams.id_last`), so the key is a window
   that ends at the current frontier; v1.0 keys on the window that ends at the last known token and
   therefore hits the prompt's own repetition. Standing still: v1.1.1 = 24.0 t/s vs v1.0 + tuned spec
   = 26.6 t/s, so v1.1.1 must not replace the production binary until that query is patched.
3. **The GPU is the bottleneck at batch = 1.** Threads 8 vs 2: 22.75 vs 12.77 t/s, so the CPU MoE
   part is roughly 25% of the token time; the GPU part is ~75%. pp512 (132 t/s = 3.8 ms/token)
   is 11x more efficient per token than decode (44 ms), i.e. decode is latency-bound.
   GPU traffic is only ~2.44 GB of dense weights per token (~58 GB/s of 288 GB/s peak).
4. **Decode is op-latency bound, not bandwidth bound.** A graph is ~125 non-view ops per layer, so
   ~5000 kernels per token at ~8 us each. Elementwise ops (ADD/MUL/SCALE/SIGMOID/RMS_NORM) outnumber
   MUL_MAT by 6:1. Cutting this needs kernel fusion, not flags.
5. **CUDA graphs are active** (`GGML_CUDA_GRAPH_DEBUG=1` shows one graph per split, reused);
   disabling them changes nothing (22.72 vs 22.67), so launch overhead is not the problem.
6. **`-ncmoe` does nothing for this model at 131k**: peak VRAM stays at 4411 MiB and speed is flat,
   i.e. expert tensors are never moved. Only `-ngl` moves layers, and moving any layer off the GPU
   costs 1.2-1.5 t/s (ngl 41/40/39 = 21.76 / 20.26 / 19.41).
7. `-ctv q4_0` (or q4_0 for both K and V) frees 320-800 MiB VRAM and is neutral on speed
   (22.56-23.05); it cannot be spent on experts because expert offload does not work.
8. `-ub 128` frees 130 MiB, decode neutral (22.96), but pp collapses to 81 t/s.
9. Threads: 6 -> 22.03, 8 -> 22.93, 12 -> 19.03. 8 is right.
10. `GGML_CUDA_FORCE_MMQ=ON` -> 22.80, `GGML_LTO=ON` -> 22.87, `GGML_CUDA_GRAPH_OPT=1` -> 22.88,
    `GGML_CUDA_GRAPH_CHUNK_SIZE=0` -> 22.87. All noise.

## Caveat about the server router
Running the same preset through a freshly started `--models-preset` router (my temp instance) gave
9.4-10.6 t/s for **both** binaries, while the long-running production router (port 8081) and all
direct `llama-server` runs gave 20.9 / 22.9. The temp router's child process was pinned to CPU 0
(`Cpus_allowed_list: 0`), which explains the 2.4x. Treat router-mode numbers from ad-hoc routers as
suspect; compare binaries on the direct server.


## Environment
* i7-9750H (6C/12T, AVX2 only, no AVX512), 62 GB DDR4-2667, GTX 1660 Ti 6 GB (TU116, **no tensor cores**).
* CUDA 13.0, `CMAKE_CUDA_ARCHITECTURES=75`.
* Model is a hybrid: dense attention + SSM/recurrent layers + sparse "lightning indexer"
  (`indexer_sel` TOP_K_MASK nodes) + 256-expert MoE.

## Next experiments
* `GGML_CUDA_FORCE_MMQ=ON` (the build log itself suggests Pascal MMQ for Turing).
* LTO / PGO / `-mtune=native` builds.
* Explain and fix the `-ncmoe` no-op, so VRAM freed by q4_0 KV can hold expert layers.
* `llama-cli` aborts with `malloc(): corrupted top size` on v1.1.1 (`llama-bench` is fine).
