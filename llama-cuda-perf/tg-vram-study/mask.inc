        // The row mask outlives the scores and must stay live during flash attention.
        if (compact && node->op == GGML_OP_LIGHTNING_INDEXER) {
            for (int j = i + 1; j < graph->n_nodes && j - i <= 8; j++) {
                struct ggml_tensor * sel = graph->nodes[j];
                if (sel->op == GGML_OP_CUSTOM && sel->src[1] == node && sel->src[0] &&
                        sel->src[0]->op == GGML_OP_TOP_K && sel->src[0]->src[0] == node) {
                    ggml_gallocr_allocate_node(galloc, sel, get_node_buffer_id(node_buffer_ids, j));
                }
            }
        }

