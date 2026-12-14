"""Relink the test package from the deployed build objects and one edited CUDA unit."""
import difflib
import os
from pathlib import Path
import shlex
import shutil
import subprocess

study = Path(__file__).resolve().parent
lab = study.parent
objroot = lab / "build"
sourcepath = lab / "source/ggml/src/ggml-cuda/mmvq.cu"
output = lab / "tg35-q8"
compiled = study / "mmvq.cu.o"
target = "bin/libggml-cuda.so.1.2.0"
obj = "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmvq.cu.o"
env = {"PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}

def command(target):
    proc = subprocess.run(["ninja", "-t", "commands", target], cwd=objroot, env=env,
                          check=True, text=True, capture_output=True)
    return shlex.split(proc.stdout.strip().splitlines()[-1])

original = sourcepath.read_text()
insertion = "#endif\n\nstatic void mul_mat_vec_q_switch_type("
edited = original.replace(insertion, (study / "q8-kernels.cu.inc").read_text() + insertion, 1)
preamble = '        static const int rows = [] {'
dispatch = '''        static const int reuse = [] {
            const char * value = std::getenv("GGML_CUDA_TU116_Q8_REUSE");
            return value ? std::atoi(value) : 0;
        }();
        if (reuse == 4) {
            launch_q8_0_reuse<4, 2>(vx, vy, dst, nrows_x, ncols_x, stride_row_x, stream);
            return;
        }
        if (reuse == 8) {
            launch_q8_0_reuse<8, 2>(vx, vy, dst, nrows_x, ncols_x, stride_row_x, stream);
            return;
        }
        if (reuse == 1 && reinterpret_cast<uintptr_t>(vx) % 4 == 0 &&
                ncols_x % (2*QK8_0) == 0 && stride_row_x % 2 == 0) {
            launch_q8_0_reuse<8, 1, true>(vx, vy, dst, nrows_x, ncols_x, stride_row_x, stream);
            return;
        }
'''
assert edited != original and edited.count(preamble) == 1
edited = edited.replace(preamble, dispatch + preamble)
src = study / "mmvq.cu"
src.write_text(edited)
relative = "ggml/src/ggml-cuda/mmvq.cu"
(study / "q8-reuse.patch").write_text("".join(difflib.unified_diff(
    original.splitlines(keepends=True), edited.splitlines(keepends=True), "a/"+relative, "b/"+relative)))
base = lab / "tg-k-scales/lib/libggml-cuda.so.1.2.0"
assert (objroot / target).read_bytes() == base.read_bytes()

build_args = command(obj)
build_args[build_args.index("-o")+1] = str(compiled)
build_args[build_args.index("-MF")+1] = str(compiled) + ".d"
build_args[build_args.index("-c")+1] = str(src)
build_args.insert(1, "-I" + str(sourcepath.parent))
subprocess.run(build_args, cwd=objroot, env=env, check=True)
if not output.exists():
    shutil.copytree(lab / "tg-k-scales", output, symlinks=True)
dest = output / "lib/libggml-cuda.so.1.2.0"
tmp = dest.with_suffix(".stage")
link = command(target)
assert link[:2] == [":","&&"] and link[-2:] == ["&&",":"]
link = link[2:-2]
substitutions = {obj: str(compiled), target: str(tmp)}
link = [substitutions.get(arg, arg) for arg in link]
for i,arg in enumerate(link):
    if arg.startswith("-Wl,--dependency-file="):
        link[i] = f"-Wl,--dependency-file={study / 'cuda-link.d'}"
    if arg.startswith("-Wl,-rpath"):
        link[i] = arg.replace(r"\$", "$")
subprocess.run(link, cwd=objroot, env=env, check=True)
os.replace(tmp, dest)
loaded = subprocess.check_output(["ldd",str(output / "bin/llama-server")], text=True, env=env)
assert "/opt/llama/lib/" not in loaded and "/opt/MATLAB/" not in loaded and "not found" not in loaded
(study / "ldd.txt").write_text(loaded)
print(dest)
