"""Compare expert placement with identical inputs and the reference output hashes."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

results = Path(__file__).resolve().parents[1] / "results"
runs = defaultdict(dict)
for line in (results / "benchmarks.jsonl").open():
    row = json.loads(line)
    key = row["label"]
    if key.startswith("tg35-share-"):
        runs[row["case"]][key.removeprefix("tg35-share-")] = row

for case in ("copy", "original", "sampling"):
    rows = runs[case]
    baseline = [r for k,r in rows.items() if k.startswith("baseline")]
    if not baseline:
        continue
    timing = ("prompt_per_second", "predicted_per_second")
    pp,tg = (median(r["timings"][k] for r in baseline) for k in timing)
    print(f"{case} pinned baseline: PP {pp:.2f} / TG {tg:.2f}")
    for label,row in sorted(rows.items()):
        if not label.startswith("share"):
            continue
        p,t = (row["timings"][k] for k in timing)
        matches = all(r["output_sha256"] == row["output_sha256"] for r in baseline)
        print(f" {label}: PP {p:.2f} ({p/pp-1:+.2%}), TG {t:.2f} ({t/tg-1:+.2%}), same hash {matches}")
