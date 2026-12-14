"""Build a CPU-only experimental library using the K-scale release objects."""
import difflib
import os
from pathlib import Path
import shlex
import shutil
import subprocess

study = Path(__file__).resolve().parent
lab = study.parent
build = lab / "build-tg-native"
baseline = lab / "tg35-direct-overlap"
package = lab / "tg35-cpu-rows"
run_env = {"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"}
path = "ggml/src/ggml-cpu/ggml-cpu.c"
obj = "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o"
quants_obj = "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/x86/quants.c.o"
target = "bin/libggml-cpu.so.1.2.0"

def command(target):
    p = subprocess.run(["ninja","-t","commands",target],cwd=build,env=run_env,capture_output=True,text=True,check=True)
    return shlex.split(p.stdout.strip().splitlines()[-1])

def replace_once(text, before, after):
    assert text.count(before) == 1, before[:96]
    return text.replace(before,after,1)

original = (lab / "tg-iq4-study/control" / path).read_text()
src = replace_once(original,
    "static int ggml_cpu_expert_prefetch_rows = 0;",
    "static int ggml_cpu_expert_prefetch_rows = 0;\n"
    "static int ggml_cpu_expert_row_tuning = 0;")
src = replace_once(src,
    "static inline void ggml_cpu_prefetch_expert_row(const char * weights, int64_t row, int64_t end, size_t stride) {",
    "static inline void ggml_cpu_prefetch_expert_row(const char * weights, int64_t row, int64_t end, size_t stride, bool q5_down) {")
src = replace_once(src,
    """        for (size_t byte = 0; byte < stride; byte += 128) {
            __builtin_prefetch(next + byte, 0, 1);
        }""",
    """        if (q5_down) {
            // A 512-element Q5_K row occupies 352 bytes.
            __builtin_prefetch(next, 0, 1);
            __builtin_prefetch(next + 256, 0, 1);
        } else {
            for (size_t byte = 0; byte < stride; byte += 128) {
                __builtin_prefetch(next + byte, 0, 1);
            }
        }""")
src = replace_once(src, "GGML_UNUSED_VARS(weights, row, end, stride);", "GGML_UNUSED_VARS(weights, row, end, stride, q5_down);")
head = src.index("static void ggml_compute_forward_mul_mat_id_one_token(")
end = src.index("static bool ggml_mul_mat_id_one_token_supported", head)
code = src[head:end]
code = replace_once(code,
    "    const size_t vec_bytes = ggml_row_size(vec_type, k);",
    """    const size_t vec_bytes = ggml_row_size(vec_type, k);
    const bool q5_down = ggml_cpu_expert_row_tuning != 0 && src0->type == GGML_TYPE_Q5_K &&
                         k == 512 && src0->nb[1] == 2*sizeof(block_q5_K);""")
start = code.index("        for (int64_t row = 0; row < src1->ne[1]; ++row) {")
stop = code.index("        ggml_barrier(params->threadpool);", start)
old_loop = code[start:stop]
prelude = """        if (ggml_cpu_expert_row_tuning == 2 && src1->type == GGML_TYPE_F32 &&
                vec_type == GGML_TYPE_Q8_K && src1->ne[1] > 1 && k/block < nth) {
            // Keep each short activation row on one worker.
            for (int i = ith; i < count; i += nth) {
                const int row = active_slots[i];
                const char * input = (const char *) src1->data + row*src1->nb[1];
                char * output = (char *) params->wdata + row*vec_bytes;
                quantize((const float *) input, output, k);
            }
        } else {
"""
code = code[:start] + prelude + "".join("    "+line+"\n" for line in old_loop.splitlines()) + "        }\n" + code[stop:]
code = replace_once(code,
    "ggml_cpu_prefetch_expert_row(weights, row, end_row, src0->nb[1]);",
    "ggml_cpu_prefetch_expert_row(weights, row, end_row, src0->nb[1], q5_down);")
code = replace_once(code,
    "ggml_cpu_prefetch_expert_row(weights2, row, end_row, second_weights->nb[1]);",
    "ggml_cpu_prefetch_expert_row(weights2, row, end_row, second_weights->nb[1], false);")
src = src[:head] + code + src[end:]
env_line = '            env = getenv("GGML_CPU_EXPERT_PREFETCH_ROWS");'
src = replace_once(src, env_line, '''            env = getenv("GGML_CPU_EXPERT_ROW_TUNING");
            ggml_cpu_expert_row_tuning = env ? atoi(env) : 0;
''' + env_line)
source_file = study / "ggml-cpu.c"
source_file.write_text(src)
(study / "cpu-rows.patch").write_text("".join(difflib.unified_diff(
    original.splitlines(keepends=True), src.splitlines(keepends=True), "a/"+path, "b/"+path)))
cpu = study / "ggml-cpu.o"
args = command(obj)
if args[0] == "ccache":
    args.pop(0)
args[args.index("-o")+1] = str(cpu)
args[args.index("-MF")+1] = str(cpu)+".d"
args[args.index("-c")+1] = str(source_file)
subprocess.run(args,cwd=build,env=run_env,check=True)
assert (lab / "tg-k-scales-study/build/quants.o").is_file()
if not package.exists():
    shutil.copytree(baseline,package,symlinks=True)
output = package / "lib/libggml-cpu.so.1.2.0"
tmp = output.with_suffix(".stage")
args = command(target)
assert args[:2] == [":","&&"] and args[-2:] == ["&&",":"]
args = args[2:-2]
replacement = {obj:str(cpu),quants_obj:str(lab/"tg-k-scales-study/build/quants.o"),target:str(tmp)}
args = [replacement.get(arg,arg) for arg in args]
for i,arg in enumerate(args):
    if arg.startswith("-Wl,-rpath,"):
        args[i] = arg.replace(r"\$", "$")
    if arg.startswith("-Wl,--dependency-file="):
        args[i] = f"-Wl,--dependency-file={study/'cpu-link.d'}"
subprocess.run(args,cwd=build,env=run_env,check=True)
os.replace(tmp,output)
loaded = subprocess.check_output(["ldd",str(package/"bin/llama-server")],text=True,env=run_env)
assert not any(p in loaded for p in ("/opt/llama/lib/","/opt/MATLAB/","not found"))
(study/"ldd.txt").write_text(loaded)
print(output)
