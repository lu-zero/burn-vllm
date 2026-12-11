#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <map>
#include <cstring>

static const char * dump_dir = nullptr;
static std::map<std::string,int> counts;
static int layer = 0;

static bool dump_cb(ggml_tensor * t, bool ask, void *) {
    if (!t || !t->name) return true;
    const char * raw = t->name;
    static const char * wanted[] = {
        "ffn_norm", "ffn_out", "ffn_moe_logits", "ffn_moe_probs_biased",
        "ffn_moe_weights_norm", "ffn_moe_weights_scaled", "ffn_moe_up",
        "ffn_moe_gate", "ffn_moe_situ", "ffn_moe_down", "ffn_moe_out",
        "l_out"
    };
    bool ok = false;
    for (auto w : wanted) {
        size_t l = strlen(w);
        if (strncmp(raw, w, l) == 0 && (raw[l] == '\0' || raw[l] == '-')) { ok = true; break; }
    }
    if (ok) {
        char suffix[16];
        snprintf(suffix, sizeof(suffix), "-%d", layer);
        const char * dash = strrchr(raw, '-');
        if (dash && strcmp(dash, suffix) != 0) ok = false;
    }
    int n = counts[raw]++;
    if (ask && ok) fprintf(stderr, "WANT %s ask=%d n=%d\n", raw, (int)ask, n);
    if (ask) return ok;
    if (t->type != GGML_TYPE_F32 || !t->data) return true;
    std::string safe(raw);
    for (char & c : safe) if (c == '/' || c == ' ') c = '_';
    std::string path = std::string(dump_dir) + "/s0_" + safe + ".bin";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return true;
    fwrite(t->data, sizeof(float), ggml_nelements(t), f);
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    llama_backend_init();
    llama_model * m = llama_model_load_from_file(argv[1], llama_model_default_params());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    dump_dir = getenv("HY4_DUMP_DIR");
    if (const char * l = getenv("HY4_DUMP_LAYER")) layer = atoi(l);
    if (dump_dir) cp.cb_eval = dump_cb;
    llama_context * ctx = llama_init_from_model(m, cp);
    std::vector<llama_token> toks;
    for (int i=3;i<argc;i++) toks.push_back(atoi(argv[i]));
    int np = toks.size();
    std::vector<int8_t> flags(np,0); flags[np-1]=1;
    llama_batch b = llama_batch_get_one(toks.data(), np); b.logits=flags.data();
    if (llama_decode(ctx,b)) return 2;
    printf("decoded\n");
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
