"""Trace prefill routes that expert uploads already read; keep routing unchanged."""
import difflib
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shlex
import shutil
import subprocess

study = Path(__file__).resolve().parent
lab = study.parent
source = lab / "source/src"
build = lab / "build"
base = lab / "tg35-direct-overlap"
package = lab / "tg35-prefill-trace"
env = {"PATH":"/usr/local/cuda-13.0/bin:/usr/bin:/bin","LANG":"C.UTF-8","HOME":"/home/benchmark"}
target = "bin/libllama.so.1.1.1"

def commands(target):
    call = subprocess.run(["ninja","-t","commands",target],cwd=build,env=env,text=True,capture_output=True,check=True)
    return shlex.split(call.stdout.strip().splitlines()[-1])

def replace_once(text,old,new):
    assert text.count(old)==1, old[:100]
    return text.replace(old,new,1)

def write(name,text):
    before = (source/name).read_text()
    assert before != text
    (study/name).write_text(text)
    relative = "src/"+name
    return "".join(difflib.unified_diff(before.splitlines(keepends=True),text.splitlines(keepends=True),
                                      "a/"+relative,"b/"+relative))

context = (source/"llama-context.cpp").read_text()
context = replace_once(context, '''        st.ids = ids;
    }

    // group consecutive experts and copy them together''',
'''        if (lctx->moe_cache) {
            lctx->moe_cache->trace_prefill_routes(src, ids, st.ids_data.data());
        }
        st.ids = ids;
    }

    // group consecutive experts and copy them together''')
header = (source/"llama-moe-cache.h").read_text()
header = replace_once(header, '''    void flush_uploads(ggml_backend_t backend);''',
'''    void flush_uploads(ggml_backend_t backend);
    void trace_prefill_routes(const ggml_tensor * weights, const ggml_tensor * ids, const int32_t * data);''')
implementation = (source/"llama-moe-cache.cpp").read_text()
implementation = replace_once(implementation, '''    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }''',
'''    void write_trace(int32_t il, int32_t n_used, const int32_t * data, size_t count) {
        const int32_t rec[3] = { il, n_used, (int32_t) count };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(data, sizeof(int32_t), count, trace);
    }

    void trace_prefill_routes(const ggml_tensor * weights, const ggml_tensor * ids_tensor, const int32_t * data) {
        if (!trace || ids_tensor->type != GGML_TYPE_I32 || ids_tensor->ne[1] <= 1 ||
                ids_tensor->ne[2] != 1 || ids_tensor->ne[3] != 1) {
            return;
        }
        const auto it = bindings.find(weights);
        if (it == bindings.end()) {
            return;
        }
        const int32_t used = (int32_t) ids_tensor->ne[0];
        const size_t count = ggml_nelements(ids_tensor);
        if (ggml_is_contiguous(ids_tensor)) {
            write_trace(it->second.il, used, data, count);
            return;
        }
        std::vector<int32_t> contiguous;
        contiguous.reserve(count);
        for (int64_t row = 0; row < ids_tensor->ne[1]; ++row) {
            for (int64_t col = 0; col < used; ++col) {
                contiguous.push_back(data[(row*ids_tensor->nb[1] + col*ids_tensor->nb[0])/sizeof(int32_t)]);
            }
        }
        write_trace(it->second.il, used, contiguous.data(), count);
    }''')
implementation = replace_once(implementation, 'write_trace(il, n_used);',
                              'write_trace(il, n_used, ids.data(), ids.size());')
implementation += '''
void llama_moe_cache::trace_prefill_routes(const ggml_tensor * weights, const ggml_tensor * ids, const int32_t * data) {
    pimpl->trace_prefill_routes(weights, ids, data);
}
'''
patch = [write("llama-context.cpp",context),write("llama-moe-cache.h",header),write("llama-moe-cache.cpp",implementation)]
(study/"prefill-trace.patch").write_text("".join(patch))

replacement = {}
baseline_objects = lab.parent / "llama-upstream-20261210/build-sm75"
dependents = (
    "llama-batch.cpp", "llama-context.cpp", "llama-graph.cpp", "llama-kv-cache.cpp",
    "llama-memory-hybrid-iswa.cpp", "llama-memory-hybrid.cpp", "llama-moe-cache.cpp",
    "llama.cpp",
)
for name in ("llama-context.h", *(n for n in dependents if n not in (
    "llama-context.cpp", "llama-moe-cache.cpp",
))):
    shutil.copyfile(source/name, study/name)

def compile_one(name):
    obj = f"src/CMakeFiles/llama.dir/{name}.o"
    output = study/(name+".o")
    args = commands(obj)
    if args[0] == "ccache":
        args.pop(0)
    args[args.index("-o")+1] = str(output)
    args[args.index("-MF")+1] = str(output)+".d"
    args[args.index("-c")+1] = str(study/name)
    args.insert(1,"-I"+str(source))
    subprocess.run(args,cwd=build,env=env,check=True)
    return obj, str(output)

with ThreadPoolExecutor(max_workers=4) as executor:
    replacement.update(executor.map(compile_one, dependents))
if not package.exists():
    shutil.copytree(base,package,symlinks=True)
dest = package / "lib/libllama.so.1.1.1"
tmp = dest.with_suffix(".stage")
replacement[target] = str(tmp)
link = commands(target)
assert link[:2] == [":","&&"] and link[-2:] == ["&&",":"]
link = link[2:-2]
for i,arg in enumerate(link):
    if arg.startswith("src/CMakeFiles/llama.dir/") and arg.endswith(".o") and arg not in replacement:
        if not (build/arg).is_file():
            assert (baseline_objects/arg).is_file(), arg
            replacement[arg] = str(baseline_objects/arg)
    if arg.startswith("-Wl,-rpath,"):
        link[i] = arg.replace(r"\$", "$")
    if arg.startswith("-Wl,--dependency-file="):
        link[i] = f"-Wl,--dependency-file={study/'llama-link.d'}"
link = [replacement.get(arg,arg) for arg in link]
subprocess.run(link,cwd=build,env=env,check=True)
os.replace(tmp,dest)
libraries = subprocess.check_output(["ldd",str(package/"bin/llama-server")],text=True,env=env)
assert not any(name in libraries for name in ("not found","/opt/MATLAB/","/opt/llama/lib/"))
(study/"ldd.txt").write_text(libraries)
print(dest)
