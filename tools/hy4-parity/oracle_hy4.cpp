#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
int main(int argc, char ** argv) {
    if (argc < 4) return 1;
    const int n_predict = atoi(argv[2]);
    llama_backend_init();
    llama_model * m = llama_model_load_from_file(argv[1], llama_model_default_params());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    llama_context * ctx = llama_init_from_model(m, cp);
    std::vector<llama_token> toks;
    for (int i=3;i<argc;i++) toks.push_back(atoi(argv[i]));
    int n_prompt = toks.size();
    std::vector<int8_t> flags(n_prompt,0); flags[n_prompt-1]=1;
    llama_batch b = llama_batch_get_one(toks.data(), n_prompt); b.logits=flags.data();
    if (llama_decode(ctx,b)) return 2;
    for (int step=0; step<n_predict; step++) {
        const float * logits = llama_get_logits_ith(ctx, step==0?n_prompt-1:0);
        int best=0; float bv=logits[0];
        for (int i=1;i<llama_vocab_n_tokens(llama_model_get_vocab(m));i++) if (logits[i]>bv) {bv=logits[i]; best=i;}
        printf("%d %.4f\n",best,bv);
        toks.push_back(best);
        std::vector<int8_t> one(1,1);
        b = llama_batch_get_one(&toks.back(),1); b.logits=one.data();
        if (llama_decode(ctx,b)) return 3;
    }
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
