# Worklog - v1.1.1 vs v1.0 @ 131k ctx

## 2026-12-10

### Settled the reference condition
The deployment allocates `ctx-size 131072`, and the llama web UI numbers (pp > 120, tg > 22)
come from short sequences inside that allocation. So the judge is now
`speed-server.sh` with `-c 131072`: KV allocated for the full context, short prompt/generation.
`llama-bench -d 131072` is *not* the same thing -- it also fills the cache, so it is 3x slower
(pp8 47 t/s, tg64 16.6 t/s) and v1.1.1 even OOMs there at `-ncmoe 41`; keep it out of the loop.

### Baselines at 131k
| build  | tg nospec | pp | VRAM peak |
|--------|----------:|----:|----------:|
| v1.0   | 22.70     | 133 | 5211 MiB |
| v1.1.1 | 22.75     | 134 | 5211 MiB |

v1.1.1 is level with v1.0 at 131k (it was 2-3% ahead at short context).

### Ngram speculation defaults are harmful
`--spec-type ngram-mod` with stock `n_max 64 / n_min 48`: draft 165 tokens, accept 59 (36%) -
tg drops to 19.7 t/s, 13% below nospec. Sweep (same prompt, 131k ctx):

| n_max / n_min | tg | draft / accepted |
|---------------|----:|------------------|
| stock 64 / 48 | 19.67 | 165 / 59 |
| 12 / 0        | 24.92 (at 8k ctx) | 67 / 56 |
| 6 / 0         | **25.90** | 54 / 53 |
| 4 / 0         | 25.26 | 53 / 49 |
| 2 / 0         | 24.74 | 42 / 42 |
| none          | 22.75 | - |

v1.0 with `n_max 6` = 25.94, so the win is config-only, not build-level.

### Where the time goes
* threads 8 -> 2 drops tg 22.75 -> 12.77, so CPU MoE is ~25% and the GPU ~75% of a token.
* pp512 is 132 t/s = 3.8 ms/token vs 44 ms/token decode: decode is latency-bound, not bandwidth-bound.
* Dense weights on GPU are 2441.78 MiB (from `-v` load log) -> ~58 GB/s at 22.7 t/s, i.e. 20% of
  288 GB/s. GPU is not bandwidth-bound either.
* CUDA graphs are already used (`GGML_CUDA_GRAPH_DEBUG=1`: one graph per split, reused);
  `GGML_CUDA_DISABLE_GRAPHS=1` gives 22.72 vs 22.67, so launches are not the problem.
* KV at 131k: 1362.66 + 340.67 MiB q8_0, RS 63.09 MiB. Total peak 5211 of 5929 MiB.

### Dead ends
* `-ncmoe N` (99 / 41 / 39 / 38): zero VRAM change and zero speed change except noise, so this
  model never moves experts. The only layer mover is `-ngl`, and it only hurts at 131k
  (42/41/40/39 layers = 22.75 / 21.76 / 20.26 / 19.41 t/s).
* `-ctv q4_0` or q4_0 for both K and V: 320-800 MiB freed, speed neutral (22.56-23.05).
  Cannot be spent on experts because expert offload is a no-op.
* `-ub 128`: decode neutral, pp collapses 134 -> 82 t/s.
* `GGML_CPU_TILED_MM_FORCE=1`: tg 8.6 t/s. Avoid.

### In flight
* `build-mmq` (`GGML_CUDA_FORCE_MMQ=ON`) and `build-lto` (`GGML_LTO=ON`) builds, to be judged
  with the same 131k protocol.

### Build-level experiments: nothing
| build / env | tg | verdict |
|-------------|----:|---------|
| stock | 22.93 | reference |
| `GGML_CUDA_FORCE_MMQ=ON` | 22.80 | noise |
| `GGML_LTO=ON` | 22.87 | noise |
| `GGML_CUDA_GRAPH_OPT=1` | 22.88 | noise |
| `GGML_CUDA_GRAPH_CHUNK_SIZE=0` | 22.87 | noise |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 22.72 | noise (so launches are not the problem) |

Repeatability check, three runs each on an idle desktop:
v1.1.1 22.90 / 22.93 / 22.97, v1.0 22.91 / 22.95. Parity, spread 0.04.

### Why decode is slow (the real wall)
Per layer the graph has ~125 non-view ops, so ~5000 kernels per token. At 43.6 ms/token that is
~8 us per kernel. Elementwise ops (ADD 39, MUL 31, SCALE 29, RMS_NORM 21, SIGMOID 19, CPY 12 per
layer) outnumber MUL_MAT (about 12) six to one, and each is a separate kernel because batch = 1.
pp512 does 3.8 ms/token, 11x better, because the same kernels carry 512 rows.
So the only levers left are (a) kernel fusion inside ggml-cuda, (b) more tokens per pass, i.e.
speculative decoding. (b) is available today; see below.

### Speculation is the only lever, and its defaults are wrong
Tuned `--spec-ngram-mod-n-match 16 --spec-ngram-mod-n-max 8 --spec-ngram-mod-n-min 0`:
27.12 / 26.56 / 26.27 t/s (v1.1.1) vs 25.38 / 26.36 / 25.17 (v1.0), i.e. +15-18% over the
22.93 nospec baseline. A second sweet spot is `n_match 12 / n_max 6` at 27.07.
Stock defaults (24 / 64 / 48) are 20.5, i.e. 11% *below* nospec: they draft 45 tokens per call
with 22% acceptance and waste the verification pass.
On novel text (Chinese essay prompt) ngram finds no match, makes zero drafts, and the tuned
settings are neutral (23.01 vs 23.06), so the change is safe for general use.

### Router-mode artifact
A freshly started `--models-preset` router gave 9.4-10.6 t/s for *both* binaries while the direct
server gave 22.9 and the long-running production router (8081) gave 20.9. The ad-hoc router's child
was found with `Cpus_allowed_list: 0` (all 8 threads on one core), which explains the 2.4x.
Do not use ad-hoc routers to compare binaries.


### Deployed 2026-12-10 21:45
`/opt/llama/model.ini` preset `[Qwen4-35B-A3B-text-think]` now carries

    spec-ngram-mod-n-match = 16
    spec-ngram-mod-n-max = 8
    spec-ngram-mod-n-min = 0

Backup of the previous file: `~/Download/llama-111/model.ini.bak-20261210`.
`systemctl --user restart llama-vision.service`, child args verified through `/v1/models`.
First request through the production router (port 8081, copy-heavy prompt):
tg 28.06 t/s, pp 141.7, draft 67 accepted 62 (was 20.89 / 165 / 59 before the change).
VRAM unchanged at 5213 MiB. Novel-text decode 24.28 t/s with zero drafts (clocks unlocked now).
Note: a repeated identical prompt hits the server prompt cache, which changes the draft behaviour,
so compare only first-pass requests.

### 2026-12-10 22:00-22:40 - the CLI crash, and why the A/B was wrong

`llama-cli` from the v1.1.1 build tree aborted with `malloc(): corrupted top size` while loading the
model. gdb backtrace: the abort happened inside `server_http_context::init_listener`, in
`/opt/llama/lib/libllama-server-impl.so`, i.e. the v1.0 shared library.

Cause: `~/.bashrc:133` exports `LD_LIBRARY_PATH=/opt/MATLAB/R2026b:/opt/llama/lib:...`, and
LD_LIBRARY_PATH is searched before DT_RUNPATH. `build-cuda/bin/llama-cli` had
`RUNPATH=/home/connor/Download/llama-111/build-cuda/bin`, so every newly built binary silently loaded
v1.0's libllama/libggml/libllama-server-impl. v1.1.1's CLI calls a server entry point that changed
between the releases -> heap corruption. `llama-server` and `llama-bench` survived on the same mixed
libraries, which is why only the CLI looked broken.

Fix: relink the build trees with DT_RPATH, which is searched before LD_LIBRARY_PATH:

    cmake -S . -B build-cuda -DCMAKE_EXE_LINKER_FLAGS="-Wl,--disable-new-dtags" \
                            -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--disable-new-dtags"
    cmake --build build-cuda --target llama-cli llama-server llama-bench -j 6

Verified: `readelf -d` shows `(RPATH) ... build-cuda/bin`, `ldd` resolves every llama/ggml library
from the build tree even with the polluted environment, and

    llama-cli -m Qwen4... -p "Say OK." -n 16 -t 8 -ngl 99 -ncmoe 41 -fa on -ctk q8_0 -ctv q8_0 -c 131072

runs and prints `Prompt: 44.1 t/s | Generation: 23.3 t/s`. build-mmq and build-lto are relinked too.

**All earlier "v1.1.1" numbers were v1.0 code.** Re-measured at 131k with clocks locked, interleaved:

    v1.1.1 nospec  24.01 / 24.08 / 23.84   pp 132
    v1.0   nospec  23.49 / 23.51 / 23.47   pp 132

v1.1.1 is +2.1% and wins all three pairs. The "exact parity" claim is withdrawn.

**v1.1.1's ngram-mod never drafts.** With the tuned flags at 131k:

    v1.1.1 spec  23.99 / 23.98   draft=None
    v1.0   spec  26.61 / 26.68   draft=67 acc=62

Instrumented `draft_one` (trace only, reverted afterwards): 158-190 calls per request, `result=0`
every single time, also with a prompt of four identical paragraphs and with n_match 3/8/16.
Position of the failure: `result[n-1] = dparams.id_last` puts the freshly sampled token into the lookup
key, so the key window ends at the current frontier and was never inserted into the table.
A standalone reproduction with `common_ngram_mod` confirms it: the "window ending at the last known
token" variant retrieves 8 drafts, the v1.1.1 variant retrieves 0.

Consequence: v1.1.1 (24.0) is slower than the deployed v1.0 + tuned ngram (26.6), so the production
binary stays at `/opt/llama/bin` unless `draft_one` is patched.
