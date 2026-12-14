#include "llama.h"
#include <cstdio>
int main() {
    const auto params=llama_context_default_params();
    std::printf("llama_context_default_params n_ctx %u\n", params.n_ctx);
    return 0;
}
