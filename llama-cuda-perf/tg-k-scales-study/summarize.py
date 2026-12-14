import json
from pathlib import Path
from statistics import median

study = Path(__file__).resolve().parent
raw = study.parent / "results/benchmarks.jsonl"
pairs_by_case = {
    "copy": (440, (("A1", "B1"), ("A2", "B2"))),
    "original": (69, (("A1", "B1"), ("A2", "B2"))),
    "sampling": (69, (("A1", "B1"), ("A2", "B2"))),
    "long16384": (16384, (("L-A", "L-B"),)),
}
records = {}
for line in raw.open():
    row = json.loads(line)
    if row["label"].startswith("tg-k-scales-"):
        records[row["case"], row["label"].removeprefix("tg-k-scales-")] = row

def check(row, n_prompt):
    cmd = row["command"][1:]
    pos = cmd.index("--port")
    assert not any("/opt/llama/lib/" in lib or "/opt/MATLAB/" in lib for lib in row["libraries"])
    assert any("/usr/local/cuda-13.0/" in lib and "/libcudart" in lib for lib in row["libraries"])
    assert row["timings"]["prompt_n"] == n_prompt and row["timings"]["predicted_n"] == 192
    assert (row["q8_rows"], row["expert_threads"], row["prefetch_expert_rows"]) == (8, 6, 8)
    assert all(row[key] for key in ("skip_gpu_misses", "compact_cpu_ids", "fuse_cpu_experts", "overlap_shared"))
    return cmd[:pos] + cmd[pos+2:]

for case, (n_prompt, labels) in pairs_by_case.items():
    pairs = [(records[case, a], records[case, b]) for a,b in labels if (case,a) in records and (case,b) in records]
    if not pairs:
        continue
    same = sum(a["output_sha256"] == b["output_sha256"] for a, b in pairs)
    print(f"{case} ({n_prompt} prompt tokens), {len(pairs)} pairs, {same} identical output hashes")
    for a, b in pairs:
        assert check(a, n_prompt) == check(b, n_prompt)
    for name, field in (("PP", "prompt_per_second"), ("TG", "predicted_per_second")):
        aa, bb = [[p[i]["timings"][field] for p in pairs] for i in (0,1)]
        before, after = median(aa), median(bb)
        deltas = ", ".join(f"{b/a-1:+.2%}" for a,b in zip(aa,bb))
        print(f"  {name} {before:.2f} -> {after:.2f} t/s ({after/before-1:+.2%}), paired {deltas}")
