from pathlib import Path
import subprocess
import sys
from threading import Event, Thread

study = Path(__file__).resolve().parent
sys.path.insert(0,str(study.parent / "results"))
import benchmark as bench

if bench.gpu_memory("nvidia-smi") > 300 or not bench.production_is_idle():
    raise SystemExit("GPU or production server is in use")

for line in (study / "q8-shapes.tsv").read_text().splitlines():
    if not bench.production_is_idle():
        raise SystemExit("Production has requested a model")
    width, rows, offset, model, _, _ = line.split("\t")
    proc = subprocess.Popen([str(study/"q8-shape-bench"), model, offset, width, rows],
                            env=bench.clean_environment())
    finished = Event()
    Thread(target=bench.watch_production, args=(proc,finished), daemon=True).start()
    try:
        if proc.wait(timeout=40):
            raise RuntimeError(f"Failed or interrupted at {width}x{rows}")
    finally:
        finished.set()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
