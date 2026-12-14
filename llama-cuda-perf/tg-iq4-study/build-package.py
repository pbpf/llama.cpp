import difflib
import os
from pathlib import Path
import shlex
import sys
import shutil
import subprocess

study = Path(__file__).resolve().parent
lab = study.parent
source = lab / "source"
build = lab / "build-tg-native"
artifact = lab / "tg-shared"
old = study / "control"
scales = len(sys.argv) > 1 and sys.argv[1] == "scales"
new = lab / "tg-k-scales-study/build" if scales else study / "blend"
for path in (old, new):
    path.mkdir(exist_ok=True)
cpu_path = "ggml/src/ggml-cpu/ggml-cpu.c"
quant_path = "ggml/src/ggml-cpu/arch/x86/quants.c"
clean = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}

def run(args, **kwargs):
    return subprocess.run(args, env=clean, check=True, **kwargs)

for name in (cpu_path, quant_path):
    path = old / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        run(["git", "-C", str(source), "show", f"HEAD:{name}"], stdout=out)
patch = lab / "results/tg-experimental-source.patch"
run(["git", "apply", "--include=" + cpu_path, str(patch)], cwd=old)
original = (old / quant_path).read_text()
new_quant = new / quant_path
new_quant.parent.mkdir(parents=True, exist_ok=True)
if scales:
    new_quant.write_text(original)
    run(["git", "apply", str(lab / "tg-k-scales-study/k-scales.patch")], cwd=new)
else:
    test = (study / "iq4-micro.c").read_text()
    func = "void ggml_vec_dot_iq4_xs_q8_K("
    begin = original.index("#if defined __AVX2__", original.index(func))
    end = original.index("#elif defined __AVX__", begin)
    first = test.index("#if defined __AVX2__", test.index("void iq4_blend("))
    last = test.index("#endif", first)
    modified = original[:begin] + test[first:last] + "\n" + original[end:]
    new_quant.write_text(modified)
    (study / "iq4-blend.patch").write_text("".join(difflib.unified_diff(
        original.splitlines(keepends=True), modified.splitlines(keepends=True), "a/"+quant_path, "b/"+quant_path)))

cpu_obj = "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o"
quant_obj = "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/x86/quants.c.o"

def commands(target):
    return run(["ninja", "-t", "commands", target], cwd=build, capture_output=True, text=True).stdout.splitlines()[-1]

def compile_file(path, target, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    command = shlex.split(commands(target))
    if command[0] == "ccache":
        command.pop(0)
    command[command.index("-MF")+1] = str(out) + ".d"
    command[command.index("-o")+1] = str(out)
    command[command.index("-c")+1] = str(path)
    if path.name == "quants.c":
        # The file retains its relative includes and repository hierarchy.
        command[command.index("-c"):command.index("-c")] = ["-I" + str(source / "ggml/src/ggml-cpu/arch/x86")]
    run(command, cwd=build)

old_cpu = old / "ggml-cpu.o"
old_quant = old / "quants.o"
new_obj = new / "quants.o"
compile_file(old / cpu_path, cpu_obj, old_cpu)
compile_file(old / quant_path, quant_obj, old_quant)
compile_file(new_quant, quant_obj, new_obj)
target = "bin/libggml-cpu.so.1.2.0"
command = shlex.split(commands(target))
assert command[:2] == [":", "&&"] and command[-2:] == ["&&", ":"]
command = command[2:-2]
targets = (("tg-k-scales", new_obj),) if scales else (("tg-iq4-control", old_quant), ("tg-iq4-blend", new_obj))
for name, quant in targets:
    package = lab / name
    if not package.exists():
        shutil.copytree(artifact, package, symlinks=True)
    output = package / "lib" / Path(target).name
    tmp = output.with_suffix(".stage")
    replacements = {cpu_obj: str(old_cpu), quant_obj: str(quant), target: str(tmp)}
    link = [replacements.get(word, word) for word in command]
    link = [word.replace(r"\$", "$") if word.startswith("-Wl,-rpath,") else word for word in link]
    for index, word in enumerate(link):
        if word.startswith("-Wl,--dependency-file="):
            link[index] = f"-Wl,--dependency-file={study / (name + '.d')}"
    run(link, cwd=build)
    os.replace(tmp, output)
    resolved = run(["ldd", str(package / "bin/llama-server")], capture_output=True, text=True).stdout
    assert all(p not in resolved for p in ("/opt/llama/lib", "/opt/MATLAB", "not found")), resolved
    print(output)
