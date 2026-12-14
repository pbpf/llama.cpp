#!/usr/bin/env bash
# A/B benchmark harness for Qwen4-35B-A3B (MoE experts on CPU, attention on CUDA)
# Measures candidate binary against the reference v1.0 binary in interleaved
# rounds so that laptop power/thermal drift affects both equally.
set -uo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
CAND=${CAND:-./build-cuda/bin/llama-bench}
REF=${REF:-/opt/llama/bin/llama-bench}
THREADS=${THREADS:-8}
REPS=${REPS:-3}
NGEN=${NGEN:-128}
NPROMPT=${NPROMPT:-512}
ROUNDS=${ROUNDS:-3}
EXTRA=${EXTRA:-}

bench_once() { # $1=binary  $2=reps
  local bin=$1 reps=$2
  "$bin" -m "$MODEL" -p "$NPROMPT" -n "$NGEN" -t "$THREADS" -r "$reps" \
         -ngl 99 -ncmoe 99 -fa on -ctk q8_0 -ctv q8_0 $EXTRA 2>&1
}

extract() { # $1=out $2=test name
  echo "$1" | awk -F'|' -v pat="$2" 'index($0,pat)>0 {split($(NF-1),a,"±"); gsub(/ /,"",a[1]); print a[1]; exit}'
}

median() { sort -n | awk '{a[NR]=$1} END{if(NR%2)print a[(NR+1)/2]; else print (a[NR/2]+a[NR/2+1])/2}'; }

# warmup (discarded): ramps GPU clocks and page cache
bench_once "$CAND" 1 >/dev/null 2>&1

for r in $(seq 1 "$ROUNDS"); do
  o=$(bench_once "$CAND" "$REPS"); ct=$(extract "$o" "tg$NGEN"); cp=$(extract "$o" pp512)
  o=$(bench_once "$REF"  "$REPS"); rt=$(extract "$o" "tg$NGEN"); rp=$(extract "$o" pp512)
  echo "round$r cand_tg=$ct ref_tg=$rt cand_pp=$cp ref_pp=$rp" >> /tmp/ab-rounds.txt
done

tail -n "$ROUNDS" /tmp/ab-rounds.txt > /tmp/ab-cur.txt
ct=$(awk '{split($2,a,"=");print a[2]}' /tmp/ab-cur.txt | median)
rt=$(awk '{split($3,a,"=");print a[2]}' /tmp/ab-cur.txt | median)
cp=$(awk '{split($4,a,"=");print a[2]}' /tmp/ab-cur.txt | median)
rp=$(awk '{split($5,a,"=");print a[2]}' /tmp/ab-cur.txt | median)
ratio=$(awk -v a="$ct" -v b="$rt" 'BEGIN{printf "%.4f", a/b}')
pratio=$(awk -v a="$cp" -v b="$rp" 'BEGIN{printf "%.4f", a/b}')

echo "cand_tg=$ct ref_tg=$rt cand_pp=$cp ref_pp=$rp"
echo "METRIC tg_vs_v1=$ratio"
echo "METRIC pp_vs_v1=$pratio"
