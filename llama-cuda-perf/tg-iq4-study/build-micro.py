from pathlib import Path
import subprocess

study = Path(__file__).resolve().parent
src = study.parent / "source/ggml/src"
source = (src / "ggml-cpu/arch/x86/quants.c").read_text()
start = source.index("void ggml_vec_dot_iq4_xs_q8_K(")
end = source.index("#elif defined __AVX__", start)
loop = source[start:end]
packed = loop[:loop.index("#if defined __AVX2__") + len("#if defined __AVX2__")] + "\n\n" + (study / "packed-loop.c.inc").read_text()
blend = loop.replace("const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);",
                     "const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));").replace(
                     "const __m128i m4b  = _mm_set1_epi8(0x0f);", "const __m256i m4b = _mm256_set1_epi8(0x0f);")
for i in (1, 2):
    blend = blend.replace(f"const __m128i q4bits_{i} = _mm_loadu_si128((const __m128i*)qs);",
                          f"const __m256i q4bits_{i} = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)qs));")
    begin = blend.index(f"const __m256i q4b_{i} = ")
    stop = blend.index(";", begin)
    blend = blend[:begin] + f"""const __m256i codes_{i} = _mm256_blend_epi32(q4bits_{i}, _mm256_srli_epi16(q4bits_{i}, 4), 0xf0);
            const __m256i q4b_{i} = _mm256_shuffle_epi8(values, _mm256_and_si256(codes_{i}, m4b))""" + blend[stop:]

includes = source[:start].split("#define GROUP_MAX_EPS")[0].replace('"../../', '"')
helpers = "#define UNUSED GGML_UNUSED\n" + source[source.index("static inline float hsum_float_8"):source.index("// horizontally add 8 int32_t")]
helpers += source[source.index("static inline __m256i mul_add_epi8"):source.index("// spread 32 bits")]
helpers += "\n#define MM256_SET_M128I(a,b) _mm256_insertf128_si256(_mm256_castsi128_si256(b),(a),1)\n"
cases = [(name, code.replace("ggml_vec_dot_iq4_xs_q8_K(", f"iq4_{name}("))
         for name, code in [("control", loop), ("packed", packed), ("blend", blend)]]
unit = study / "iq4-micro.c"
unit.write_text(includes + helpers + "\n".join(code + "#endif\n}\n" for _, code in cases))
subprocess.run(["/usr/bin/cc", "-O3", "-DNDEBUG", "-march=native", "-fPIC", "-shared", "-I"+str(src),
                "-I"+str(src/"ggml-cpu"), "-I"+str(src.parent/"include"),
                str(unit), "-o", str(study/"libiq4-micro.so")], check=True)
