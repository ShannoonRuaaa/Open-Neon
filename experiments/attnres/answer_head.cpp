#include "gguf.h"
#include "ggml.h"
#include <cstdio>
#include <vector>
#include <cstring>

extern "C" int read_head(const char *path, float *norm, float *weights) {
    auto g=gguf_init_from_file(path,{true,nullptr});
    if (!g) return 1;
    auto f=fopen(path,"rb");
    if (!f) {gguf_free(g); return 2;}
    auto read=[&](const char *name,float *out,int rows) {
        auto id=gguf_find_tensor(g,name);
        if (id<0 && rows>1) id=gguf_find_tensor(g,"token_embd.weight");
        if (id<0) return false;
        auto ne=gguf_get_tensor_ne(g,id);
        if(ne[0]!=2816 || ne[1]!=rows) return false;
        auto type=gguf_get_tensor_type(g,id);
        auto traits=ggml_get_type_traits(type);
        auto bytes=ggml_row_size(type,2816);
        if (!traits || (type!=GGML_TYPE_F32 && !traits->to_float)) return false;
        if(fseek(f,gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id),SEEK_SET)) return false;
        std::vector<unsigned char> buf(bytes);
        for(int i=0;i<rows;i++,out+=2816){
            if(fread(buf.data(),1,bytes,f)!=bytes) return false;
            if(type==GGML_TYPE_F32) memcpy(out,buf.data(),bytes);
            else traits->to_float(buf.data(),out,2816);
        }
        return true;
    };
    bool ok=read("output_norm.weight",norm,1) && read("output.weight",weights,262144);
    fclose(f);
    gguf_free(g);
    return ok?0:3;
}
