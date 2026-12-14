from build import *
c=original
def edit(a,repl):
    global c
    assert c.count(a)==1
    c=c.replace(a,repl)
edit('    bool allocated;\n};','    bool allocated;\n    bool indexer_mask;\n};')
edit('    // count number of children and views', '''    const char * setting = getenv("GGML_COMPACT_INDEXER");
    const bool compact = setting && strcmp(setting, "1") == 0;
    bool has_mask = false;

    // count number of children and views''')
edit('            ggml_gallocr_hash_get(galloc, src)->n_children += 1;', '''            struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
            hn->n_children += 1;
            if (compact && node->op == GGML_OP_LIGHTNING_INDEXER && j == 3 && src->op == GGML_OP_NONE && !src->view_src) {
                hn->indexer_mask = true;
                has_mask = true;
            }''')
edit('    // allocate tensors\n','''    // Place shared mask copies before the temporary expert weights.
    if (has_mask) {
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (node->op == GGML_OP_NONE && node->type == GGML_TYPE_F16 && !node->view_src) {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
                if (hn->indexer_mask && hn->n_children > 1) {
                    ggml_gallocr_allocate_node(galloc, node, get_node_buffer_id(node_buffer_ids, i));
                }
            }
        }
    }

    // allocate tensors
''')
edit('        // allocate node\n', (here/'mask.inc').read_text().replace('if (compact && node->op == GGML_OP_LIGHTNING_INDEXER)', 'if (has_mask && node->op == GGML_OP_LIGHTNING_INDEXER)').replace('sel->op == GGML_OP_CUSTOM && sel->src[1]', 'sel->op == GGML_OP_CUSTOM && !sel->view_src && sel->src[1]')+'        // allocate node\n')
build('narrow',c)
