#!/usr/bin/env bash
# Fast benchmark: Qwen4-35B-A3B MoE, GPU path (attention/dense on CUDA, experts on CPU).
# Reported metric = best (max) tg over N invocations: robust against desktop/interrupt noise.
set -uo pipefail
cd "$(dirname "$0")"

BIN=${BIN:-./build-cuda/bin/llama-bench}
MODEL=${MODEL:-/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
THREADS=${THREADS:-8}
REPS=${REPS:-3}
INVOCATIONS=${INVOCATIONS:-3}
NGEN=${NGEN:-128}
NPROMPT=${NPROMPT:-512}
EXTRA=${EXTRA:-}
NCMOE=${NCMOE:-99}
DEPTH=${DEPTH:-131072}

get_ts() { awk -F'|' -v pat="$1" 'index($0,pat)>0 {split($(NF-1),a,"±"); gsub(/ /,"",a[1]); print a[1]; exit}'; }

warm=0
tgs=(); pps=()
for i in $(seq 1 "$INVOCATIONS"); do
  # first invocation also warms GPU clocks / page cache
  out=$("$BIN" -m "$MODEL" -p "$NPROMPT" -n "$NGEN" -t "$THREADS" -r "$REPS" \
        -d "$DEPTH" -ngl 99 -ncmoe "$NCMOE" -fa on -ctk q8_0 -ctv q8_0 $EXTRA 2>&1)
  t=$(echo "$out" | get_ts "tg$NGEN"); p=$(echo "$out" | get_ts pp512)
  if [ "${warm:-0}" = "1" ] && [ -n "$t" ]; then tgs+=("$t"); pps+=("$p"); fi
  warm=1
  echo "$out" > /tmp/last-bench-$i.txt
done

[ ${#tgs[@]} -eq 0 ] && { echo "BENCH_FAILED"; tail -5 /tmp/last-bench-1.txt; exit 1; }

tg=$(printf "%s\n" "${tgs[@]}" | sort -n | tail -1)
pp=$(printf "%s\n" "${pps[@]}" | sort -n | tail -1)
echo "tg_reps=${tgs[*]} pp_reps=${pps[*]}"
echo "METRIC tg${NGEN}_d${DEPTH}=$tg"
echo "METRIC pp${NPROMPT}_d${DEPTH}=$pp"
