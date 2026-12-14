import json
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

stage = Path(__file__).resolve().parent
sys.path.insert(0, str(stage.parent / "results"))
from benchmark import ALIAS, measure, request

port = 8081
cases = ("copy", "original", "sampling")

def status():
    return {e["id"]: e["status"]["value"] for e in request(port, "v1/models")["data"]}

def unload_if_idle():
    states = status()
    if all(v == "unloaded" for v in states.values()):
        return
    if any(v != "unloaded" for k, v in states.items() if k != ALIAS) or states[ALIAS] != "loaded":
        raise RuntimeError("其他模型处于活动状态")
    slots = request(port, "slots?" + urlencode({"model": ALIAS}))
    if not slots or any(s["is_processing"] for s in slots):
        raise RuntimeError("模型正在服务其他请求")
    request(port, "models/unload", {"model": ALIAS})
    for _ in range(80):
        if status()[ALIAS] == "unloaded":
            return
        time.sleep(0.25)
    raise RuntimeError("模型尚未卸载")

unload_if_idle()
request(port, "completion", {"model": ALIAS, "prompt": "Count to eight using short words.", "n_predict": 16,
                            "temperature": 0, "cache_prompt": False, "ignore_eos": True})
refs = {}
for line in (stage.parent / "results/benchmarks.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["label"] == "tg-verify-1-B":
        refs[row["case"]] = row
results = []
for case in cases:
    result = measure(port, case, 192)
    ref = refs[case]
    result["reference_sha256"] = ref["output_sha256"]
    result["matches_reference"] = result["output_sha256"] == ref["output_sha256"]
    assert result["timings"]["prompt_n"] == ref["timings"]["prompt_n"]
    print(json.dumps(result), flush=True)
    results.append(result)
(stage / "matched-production.json").write_text(json.dumps(results, indent=2) + "\n")
unload_if_idle()
print("final:", status(), request(port, "health"))
