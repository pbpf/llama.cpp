from pathlib import Path
import difflib
import subprocess

study = Path(__file__).resolve().parent
src = study.parent / "source/ggml/src"
relative = "ggml/src/ggml-cpu/arch/x86/quants.c"
source = subprocess.check_output(["git", "-C", str(src), "show", "HEAD:" + relative], text=True)
helper = (study / "k-scales.inc").read_text()
modified = source
for name in ("q4", "q5"):
    func = f"void ggml_vec_dot_{name}_K_q8_K("
    start = modified.index(func)
    avx2 = modified.index("#if defined __AVX2__", start)
    end = modified.index("#elif defined __AVX__", avx2)
    initial = modified[start:avx2]
    declarations = initial.index("    static const uint32_t kmask1")
    initial = initial[:declarations] + "#if !defined(__AVX2__)\n" + initial[declarations:] + "#endif\n\n"
    chunk = modified[avx2:end]
    scaling = chunk.index("        memcpy(utmp,")
    tail = chunk.index("\n", chunk.index("const __m256i mins_and_scales =", scaling))
    prefix = "        const __m256i mins_and_scales = unpack_q4q5_K_scales_avx2(x + i);"
    if name == "q4":
        prefix += "\n\n        const uint8_t * GGML_RESTRICT q4 = x[i].qs;\n        const int8_t * GGML_RESTRICT q8 = y[i].qs;"
    modified = modified[:start] + initial + chunk[:scaling] + prefix + chunk[tail:] + modified[end:]

first = modified.index("void ggml_vec_dot_q4_K_q8_K(")
modified = modified[:first] + helper + modified[first:]
(study / "k-scales.patch").write_text("".join(difflib.unified_diff(source.splitlines(keepends=True),
    modified.splitlines(keepends=True), "a/"+relative, "b/"+relative)))
functions = []
for name in ("q4", "q5"):
    func = f"void ggml_vec_dot_{name}_K_q8_K("
    start = modified.index(func)
    end = modified.index("#elif defined __AVX__", start)
    functions.append(modified[start:end].replace(func, f"void dot_{name}_scales(") + "#endif\n}\n")
includes = source.split("#define GROUP_MAX_EPS")[0].replace('"../../', '"')
helpers = source[source.index("static inline float hsum_float_8"):source.index("// horizontally add 8 int32_t")]
start = source.index("static inline __m256i get_scale_shuffle_k4(")
end = source.index("\n}", start) + 3
helpers += source[start:end]
start = source.index("static inline __m256i bytes_from_bits_32(")
end = source.index("\n}", start) + 3
helpers += source[start:end]
unit = study / "k-scales-micro.c"
unit.write_text(includes + "#define UNUSED GGML_UNUSED\n" + helpers +
                "\n#define MM256_SET_M128I(a,b) _mm256_insertf128_si256(_mm256_castsi128_si256(b),(a),1)\n" +
                helper + "\n".join(functions))
subprocess.run(["/usr/bin/cc", "-O3", "-DNDEBUG", "-march=native", "-fPIC", "-shared",
                "-I"+str(src), "-I"+str(src/"ggml-cpu"), "-I"+str(src.parent/"include"),
                str(unit), "-o", str(study/"libk-scales-micro.so")], check=True)
