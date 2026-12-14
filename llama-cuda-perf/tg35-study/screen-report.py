"""Inspect the real TG output hashes and the speed of paired tests."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

study = Path(__file__).resolve().parent
results = study.parent / "results"
cases = ("copy", "original", "sampling", "long16384")
expected = {"copy":440, "original":69, "sampling":69, "long16384":16384}
runs = defaultdict(dict)
references = {}
for text in (results / "benchmarks.jsonl").read_text().splitlines():
    row = json.loads(text)
    if row["label"] in ("tg-verify-1-B","tg-verify-long-B"):
        references[row["case"]] = row["output_sha256"]
    if row["label"].startswith("tg35-"):
        runs[row["case"]][row["label"]] = row

for family, control, candidate in (("affinity","A","B"),("dma","A","B"),("direct","C","B")):
    prefixes = f"tg35-{family}-"
    print(family)
    for case in cases:
        records = runs[case]
        samples = [(records[prefixes+control+str(i)],records[prefixes+candidate+str(i)])
                   for i in range(1,3)
                   if prefixes+control+str(i) in records and prefixes+candidate+str(i) in records]
        if not samples:
            continue
        for pair in samples:
            for row in pair:
                args = row["command"]
                assert all(args[args.index(f)+1] == v for f,v in (
                    ("--ctx-size","131072"), ("--moe-cache-mib","896"), ("--moe-cache-cpu-share","0.9"),
                    ("--cache-type-k","q8_0"), ("--cache-type-v","q8_0"), ("--spec-type","none")
                ))
                assert row["timings"]["prompt_n"] == expected[case] and row["timings"]["predicted_n"] == 192
                assert not any("/opt/llama/lib/" in lib or "/opt/MATLAB/" in lib for lib in row["libraries"])
        equal = sum(a["output_sha256"] == b["output_sha256"] == references[case] for a,b in samples)
        a_pp,b_pp = [median(pair[i]["timings"]["prompt_per_second"] for pair in samples) for i in range(2)]
        a_tg,b_tg = [[pair[i]["timings"]["predicted_per_second"] for pair in samples] for i in range(2)]
        deltas = f"PP {b_pp/a_pp-1:+.2%}, TG {median(b_tg)/median(a_tg)-1:+.2%}"
        before = ", ".join(f"{value:.2f}" for value in a_tg)
        after = ", ".join(f"{value:.2f}" for value in b_tg)
        print(f"  {case}: {deltas}; TG [{before}] -> [{after}]; hashes {equal}/{len(samples)}")
for label,row in runs["long16384"].items():
    timing = row["timings"]
    print(f"{label}: PP {timing['prompt_per_second']:.2f}; TG {timing['predicted_per_second']:.2f}; "
          f"reference hash match {row['output_sha256'] == references['long16384']}")
