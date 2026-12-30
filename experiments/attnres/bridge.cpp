// b13810 only. Single model, single sequence, no concurrent calls.
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>

using hook_t = int (*)(const char *, float *, int);
static llama_model * model;
static llama_context * ctx;
static hook_t hook;
static bool extended;
static int context_size = 4096;
static bool compact_swa = false;
extern "C" bool configure_window(int capacity, bool compact) {
    if (ctx || capacity < 4096 || capacity > 16384 || capacity % 256 != 0) return false;
    extended = true;
    context_size = capacity;
    compact_swa = compact;
    return true;
}
extern "C" int active_window() { return ctx ? llama_n_ctx(ctx) : 0; }
#ifdef NEON_COLLECT
static int nseq;
extern "C" void teacher_sequences(int n) { nseq=n; }
#endif
extern "C" void enable_long_context() { extended = true; }
#ifdef NEON_SM120
extern "C" bool gpu_visit(const char *, float *, int, bool);
extern "C" bool gpu_complete();
extern "C" void gpu_reset();
#ifdef NEON_PROOF
extern "C" bool proof_apply(float *, int);
#endif
static bool accelerated;
#endif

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
#ifdef NEON_SM120
    if (accelerated) {
        const char *buffer = ggml_backend_buffer_name(t->buffer);
        bool success = gpu_visit(name, (float *)t->data, ggml_nelements(t)/2816, !strcmp(buffer,"CUDA0"));
#ifdef NEON_PROOF
        if (success && gpu_complete()) success = proof_apply((float *)t->data,ggml_nelements(t)/2816);
#endif
        if (!success) fprintf(stderr, "Residual callback rejected %s on %s\n", name, buffer);
        return success;
    }
#endif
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
#ifdef NEON_SM120
    accelerated = false;
#endif
    if (ctx) llama_free(ctx);
    hook = fn;
    auto p = llama_context_default_params();
    p.n_ctx = 512;
#ifdef NEON_COLLECT
    if (nseq) {
        p.n_seq_max=nseq;
        p.kv_unified=true;
    }
#endif
    if (extended) {
        p.n_ctx = context_size;
        p.swa_full = !compact_swa;
        p.type_k = p.type_v = GGML_TYPE_Q8_0;
    }
    p.n_batch = 256;
    p.n_ubatch = 128;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (hook) p.cb_eval = observe;
    ctx = llama_init_from_model(model, p);
    return ctx != nullptr;
}

#ifdef NEON_SM120
static int noop(const char *, float *, int) { return 0; }
extern "C" bool configure_gpu() {
    if (!configure(noop)) return false;
    accelerated = true;
    return true;
}
#endif

extern "C" int encode(const char * s, llama_token * ids, int cap) {
    return llama_tokenize(llama_model_get_vocab(model), s, strlen(s), ids, cap, true, true);
}

extern "C" int piece(int id, char * buf, int cap) {
    auto v = llama_model_get_vocab(model);
    if (llama_vocab_is_eog(v, id)) return 0;
    return llama_token_to_piece(v, id, buf, cap, 0, true);
}

static float * run_ids(llama_token * ids, int n, bool reset) {
    if (n < 1 || n > 128) return nullptr;
    if (reset) llama_memory_clear(llama_get_memory(ctx), true);
#ifdef NEON_SM120
    if (accelerated) gpu_reset();
#endif
    std::vector<int8_t> all(n, 1); // Keep the token dimension through the final layer.
    llama_batch batch{};
    batch.n_tokens = n;
    batch.token = ids;
    batch.logits = all.data();
    if (llama_decode(ctx, batch)) return nullptr;
#ifdef NEON_SM120
    if (accelerated && !gpu_complete()) return nullptr;
#endif
    return llama_get_logits_ith(ctx, 0);
}

extern "C" float * forward_ids(llama_token * ids, int n) { return run_ids(ids, n, true); }
extern "C" float * next_id(llama_token token) { return run_ids(&token, 1, false); }
#ifdef NEON_COLLECT
// Separate sequence IDs and positions prevent attention across examples.
extern "C" int teacher_batch(llama_token * ids, int * lengths, int count) {
    if (!ctx || count<=0 || count>nseq) return -1;
    llama_memory_clear(llama_get_memory(ctx), false);
    auto batch=llama_batch_init(128,0,1);
    int k=0;
    for(int i=0;i<count;i++){
        if(lengths[i]<1 || k+lengths[i]>128) { llama_batch_free(batch); return -2; }
        for(int j=0;j<lengths[i];j++,k++){
            batch.token[k]=ids[k];
            batch.pos[k]=j;
            batch.n_seq_id[k]=1;
            batch.seq_id[k][0]=i;
            batch.logits[k]=j==lengths[i]-1;
        }
    }
    batch.n_tokens=k;
    int rc=llama_decode(ctx,batch);
    llama_synchronize(ctx);
    llama_batch_free(batch);
    return rc;
}
#endif
extern "C" float * prefill(llama_token * ids, int n) {
    if (n < 1 || n > (extended ? context_size : 512)) return nullptr;
    float * logits = nullptr;
    for (int i=0; i<n; i+=128) {
        int len = n-i < 128 ? n-i : 128;
        logits = run_ids(ids+i, len, i == 0);
        if (!logits) return nullptr;
        logits = llama_get_logits_ith(ctx, -1);
    }
    return logits;
}

extern "C" void shutdown_model() {
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
    llama_backend_free();
}
