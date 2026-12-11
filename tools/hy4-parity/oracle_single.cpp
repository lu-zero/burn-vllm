// Greedy decode with every token (prompt included) decoded one at a time,
// single threaded. This is the regime burn-vllm's Hy4 CPU path implements, so
// it is the reference for golden-single-decode.txt.
//
// usage: oracle_single MODEL N token...   (prompt tokens; prints N greedy tokens)
//
// llama.cpp's default regime batches the prompt instead, which routes the prompt
// positions through its gemm kernels; their rounding differs from the gemv
// kernels used for single-token decode, so near-tie argmaxes can differ between
// the two regimes (see README.md).
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    llama_backend_init();
    llama_model * m = llama_model_load_from_file(argv[1], llama_model_default_params());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_threads = 1; cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(m, cp);
    const int n = atoi(argv[2]);
    const int n_prompt = argc - 3;
    llama_token cur = 0;
    for (int step = 0; step < n_prompt + n - 1; ++step) {
        llama_token tok = step < n_prompt ? (llama_token) atoi(argv[step + 3]) : cur;
        llama_batch b = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, b)) return 2;
        const float * logits = llama_get_logits_ith(ctx, -1);
        const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
        int best = 0;
        for (int i = 1; i < nv; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        cur = best;
        if (step >= n_prompt - 1) printf("%d ", cur);
    }
    printf("\n");
    return 0;
}
