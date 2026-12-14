#include "ggml-backend.h"
#include <dlfcn.h>
#include <nvtx3/nvToolsExt.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * graph) {
    typedef enum ggml_status (*compute_t)(ggml_backend_t, struct ggml_cgraph *);
    typedef bool (*is_cpu_t)(ggml_backend_t);
    typedef int (*node_count_t)(const struct ggml_cgraph *);
    typedef struct ggml_tensor * (*node_at_t)(struct ggml_cgraph *, int);
    static compute_t compute;
    static is_cpu_t is_cpu;
    static node_count_t node_count;
    static node_at_t node_at;

    if (!compute) {
        compute = (compute_t)dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
        is_cpu = (is_cpu_t)dlsym(RTLD_NEXT, "ggml_backend_is_cpu");
        node_count = (node_count_t)dlsym(RTLD_NEXT, "ggml_graph_n_nodes");
        node_at = (node_at_t)dlsym(RTLD_NEXT, "ggml_graph_node");
        if (!compute || !is_cpu || !node_count || !node_at) {
            abort();
        }
    }

    if (!is_cpu(backend)) {
        return compute(backend, graph);
    }
    const int count = node_count(graph);
    bool moe = false;
    bool compact_routes = true;
    uint64_t weight_bytes = 0;
    for (int i = 0; i < count; ++i) {
        const struct ggml_tensor * node = node_at(graph, i);
        if (node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        moe = true;
        const struct ggml_tensor * ids = node->src[2];
        const struct ggml_tensor * base = ids->view_src;
        if (!base || strncmp(base->name, "moe_cache.cpu_ids-", sizeof("moe_cache.cpu_ids-") - 1) != 0 || ids->ne[1] != 1) {
            compact_routes = false;
            continue;
        }
        for (int64_t j = 0; j < ids->ne[0]; ++j) {
            const int32_t expert = *(const int32_t *) ((const char *) ids->data + j*ids->nb[0]);
            if (expert >= 0) {
                weight_bytes += node->src[0]->nb[2];
            }
        }
    }
    nvtxEventAttributes_t attributes = { 0 };
    attributes.version = NVTX_VERSION;
    attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attributes.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attributes.message.ascii = moe ? "CPU MoE graph" : "CPU other graph";
    if (moe && compact_routes) {
        attributes.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
        attributes.payload.ullValue = weight_bytes;
    }
    nvtxRangePushEx(&attributes);
    const enum ggml_status status = compute(backend, graph);
    nvtxRangePop();
    return status;
}
