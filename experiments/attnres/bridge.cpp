// b13810 only. Single model, single sequence, no concurrent calls.
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>

using hook_t = int (*)(const char *, float *, int);
static llama_model * model;
static llama_context * ctx;
static hook_t hook;

static bool observe(ggml_tensor * t, bool ask, void *) {
    const char * name = t->name;
    if (ask) {
        for (auto prefix : {"inp_scaled", "attn_post_norm-", "attn_out-", "ffn_post_norm-", "l_out-", "h_nextn"}) {
            if (!strncmp(name, prefix, strlen(prefix))) return true;
        }
        return false;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != 2816) {
        fprintf(stderr, "Unexpected tensor layout: %s\n", name);
        return false;
    }
    std::vector<float> data(ggml_nelements(t));
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    int action = hook(name, data.data(), data.size()/2816);
    if (action == 1) ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    return action >= 0;
}

extern "C" int load_model(const char * file, const char * plugins) {
    ggml_backend_load_all_from_path(plugins);
    llama_backend_init();
    auto p = llama_model_default_params();
    p.n_gpu_layers = 99;
    model = llama_model_load_from_file(file, p);
    if (!model || llama_model_n_embd(model) != 2816 || llama_model_n_layer(model) != 30) return -1;
    return llama_vocab_n_tokens(llama_model_get_vocab(model));
}

extern "C" bool configure(hook_t fn) {
    if (ctx) llama_free(ctx);
    hook = fn;
    auto p = llama_context_default_params();
    p.n_ctx = 512;
    p.n_batch = 256;
    p.n_ubatch = 128;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (hook) p.cb_eval = observe;
    ctx = llama_init_from_model(model, p);
    return ctx != nullptr;
}

extern "C" int encode(const char * s, llama_token * ids, int cap) {
    return llama_tokenize(llama_model_get_vocab(model), s, strlen(s), ids, cap, true, true);
}

extern "C" int piece(int id, char * buf, int cap) {
    auto v = llama_model_get_vocab(model);
    if (llama_vocab_is_eog(v, id)) return 0;
    return llama_token_to_piece(v, id, buf, cap, 0, true);
}

extern "C" float * forward_ids(llama_token * ids, int n) {
    if (n < 1 || n > 128) return nullptr;
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<int8_t> all(n, 1); // Keep the token dimension through the final layer.
    llama_batch batch{};
    batch.n_tokens = n;
    batch.token = ids;
    batch.logits = all.data();
    if (llama_decode(ctx, batch)) return nullptr;
    return llama_get_logits_ith(ctx, 0);
}

extern "C" void shutdown_model() {
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
    llama_backend_free();
}
