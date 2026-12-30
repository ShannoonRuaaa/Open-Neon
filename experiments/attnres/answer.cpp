#include "bridge.cpp"
extern "C" float * answer_logits() { return llama_get_logits(ctx); }
