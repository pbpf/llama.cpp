set -eu
cd "$(dirname "$0")"
export PATH=/usr/bin:/bin
unset LD_LIBRARY_PATH LD_PRELOAD CPATH LIBRARY_PATH
gcc -I ../llama.cpp-qwen4-1660ti/ggml/include -O2 -Wall verify-dot.c -o verify-dot -L base/lib -Wl,-rpath,"$PWD/base/lib" -lggml-cpu -lggml-base -ldl
./verify-dot "$1"/lib/libggml-cpu.so.1 /opt/llama/lib/llama.cpp/models/*IQ4_XS-00001-of-00002.gguf
