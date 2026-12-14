"""Build the ordered-row CUDA experiment from the deployed CUDA build's objects."""
import difflib
import os
from pathlib import Path
import shlex
import shutil
import subprocess

study = Path(__file__).resolve().parent
lab = study.parent
build = lab / "build"
package = lab / "tg35-indexer"
base = lab / "tg-k-scales"
cuda = lab / "source/ggml/src/ggml-cuda"
target = "bin/libggml-cuda.so.1.2.0"
obj = "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/top-k-mask.cu.o"
env = {"PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}

def command(output):
    result = subprocess.run(
        ["ninja", "-t", "commands", output], cwd=build, env=env,
        text=True, capture_output=True, check=True,
    )
    return shlex.split(result.stdout.strip().splitlines()[-1])

name = "top-k-mask.cu"
original = (cuda / name).read_text()
declaration = "template <typename T>\nstatic void top_k_rows_cuda("
assert original.count(declaration) == 1
edited = original.replace(declaration, (study / "ordered-rows.cu.inc").read_text() + "\n" + declaration)
call = """    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int block_size = 256;"""
assert edited.count(call) == 1
edited = edited.replace(call, """    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (top_k_rows_ordered_cuda<T>(ctx, dst, top_k, score, blocks, extra, n_res, n_kv, n_pick)) {
        return;
    }
#endif

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int block_size = 256;""")

source = study / name
source.write_text(edited)
relative = f"ggml/src/ggml-cuda/{name}"
(study / "ordered-rows.patch").write_text("".join(difflib.unified_diff(
    original.splitlines(keepends=True), edited.splitlines(keepends=True),
    f"a/{relative}", f"b/{relative}",
)))
assert (build / target).read_bytes() == (base / "lib" / Path(target).name).read_bytes()

compiled = study / f"{name}.o"
args = command(obj)
args[args.index("-o")+1] = str(compiled)
args[args.index("-MF")+1] = str(compiled)+".d"
args[args.index("-c")+1] = str(source)
args.insert(1, "-I"+str(cuda))
subprocess.run(args, cwd=build, env=env, check=True)
if not package.exists():
    shutil.copytree(base, package, symlinks=True)
dest = package / "lib" / Path(target).name
temporary = dest.with_suffix(".stage")
link = command(target)
assert link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"]
substitutions = {obj: str(compiled), target: str(temporary)}
link = [substitutions.get(arg, arg) for arg in link[2:-2]]
for i, arg in enumerate(link):
    if arg.startswith("-Wl,--dependency-file="):
        link[i] = f"-Wl,--dependency-file={study/'cuda-link.d'}"
    if arg.startswith("-Wl,-rpath,"):
        link[i] = arg.replace(r"\$", "$")
subprocess.run(link, cwd=build, env=env, check=True)
os.replace(temporary, dest)
libraries = subprocess.check_output(["ldd",str(package/"bin/llama-server")], text=True, env=env)
assert not any(p in libraries for p in ("/opt/MATLAB/", "/opt/llama/lib/", "not found"))
(study / "ldd.txt").write_text(libraries)
print(dest)
