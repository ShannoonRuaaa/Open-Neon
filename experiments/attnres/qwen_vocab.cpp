#include "llama.h"
#include <cstring>
static llama_model *model;
extern "C" int load_vocab(const char *path) {
    llama_backend_init();
    auto p=llama_model_default_params();
    p.vocab_only=true;
    p.n_gpu_layers=0;
    model=llama_model_load_from_file(path,p);
    return model?llama_vocab_n_tokens(llama_model_get_vocab(model)):-1;
}
extern "C" int encode(const char *s,llama_token *buf,int cap) {
    return llama_tokenize(llama_model_get_vocab(model),s,strlen(s),buf,cap,true,true);
}
