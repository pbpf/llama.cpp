#include <nvtx3/nvToolsExt.h>

void qwen4_range_push(const char *name) { nvtxRangePushA(name); }
void qwen4_range_pop(void) { nvtxRangePop(); }
