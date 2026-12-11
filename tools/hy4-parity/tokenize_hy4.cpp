#include "llama.h"
#include <cstdio>
#include <vector>
#include <string>
int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    llama_backend_init();
    llama_model * m = llama_model_load_from_file(argv[1], llama_model_default_params());
    auto * vocab = llama_model_get_vocab(m);
    std::string text = argv[2];
    std::vector<llama_token> toks(text.size()+4);
    int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, true);
    for (int i=0;i<n;i++) printf("%d%s", toks[i], i+1<n?",":"");
    printf("\n");
    llama_model_free(m); llama_backend_free();
    return 0;
}
