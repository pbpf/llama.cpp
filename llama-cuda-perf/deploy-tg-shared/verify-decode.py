import json
import sys
from pathlib import Path

stage = Path(__file__).resolve().parent
sys.path.insert(0, str(stage.parent / "results"))
from benchmark import measure, verify_libraries
from types import SimpleNamespace

data = json.loads((stage / "verify-production.json").read_text())
expected_env = dict(line.removeprefix("Environment=").split("=", 1)
                    for line in (stage / "50-tg-shared.conf").read_text().splitlines()
                    if line.startswith("Environment="))
binary = Path("/opt/llama/bin/llama-server").resolve()
for role in ("router", "worker"):
    pid = data[role + "_pid"]
    environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    for key, value in expected_env.items():
        if f"{key}={value}".encode() not in environ:
            raise RuntimeError(f"{role} missing {key}")
    data[role + "_libraries"] = verify_libraries(SimpleNamespace(pid=pid), binary)
data["tuning_environment"] = expected_env
result = measure(8081, "copy", 192)
if result["timings"]["prompt_n"] != 440:
    raise RuntimeError(f"unexpected prompt size {result}")
with (stage.parent / "results/benchmarks.jsonl").open() as records:
    reference = next(row for row in map(json.loads, records)
                     if row["label"] == "tg-verify-1-B" and row["case"] == "copy")
result["reference_sha256"] = reference["output_sha256"]
result["matches_reference"] = result["output_sha256"] == result["reference_sha256"]
data["copy"] = result
(stage / "verify-production.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False))
