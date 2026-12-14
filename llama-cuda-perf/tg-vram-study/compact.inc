    // Keep the shared indexer mask below temporary copies of expert weights.
    const bool compact = getenv("GGML_COMPACT_INDEXER") != NULL;
    if (compact) {
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (node->op == GGML_OP_NONE && node->type == GGML_TYPE_F16 && !node->view_src &&
                    ggml_gallocr_hash_get(galloc, node)->n_children > 1) {
                ggml_gallocr_allocate_node(galloc, node, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

