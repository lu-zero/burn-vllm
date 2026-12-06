// Dump every tensor of ONE batched decode (llama.cpp's default prefill regime).
// usage: dump_batch MODEL token...      (HY4_DUMP_DIR set, optional HY4_DUMP_PAT)
// F32 tensors are written whole (all token rows); F16 tensors are widened to F32.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char * dump_dir = nullptr;
static const char * pat = nullptr;

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (!t || !t->name) return true;
    std::string n(t->name);
    bool ok = pat && n.find(pat) != std::string::npos;
    if (ask) return ok;
    if (!ok || !dump_dir) return true;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) return true;
    if (!ggml_is_contiguous(t)) return true;
    std::string safe = n;
    for (char & c : safe) if (c == '/' || c == ' ' || c == '.') c = '_';
    std::string path = std::string(dump_dir) + "/s0_" + safe + ".bin";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return true;
    const int64_t nel = ggml_nelements(t);
    if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * src = (const ggml_fp16_t *) t->data;
        for (int64_t i = 0; i < nel; ++i) {
            float v = ggml_fp16_to_fp32(src[i]);
            fwrite(&v, sizeof(float), 1, f);
        }
    } else {
        fwrite(t->data, sizeof(float), nel, f);
    }
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    llama_backend_init();
    llama_model * m = llama_model_load_from_file(argv[1], llama_model_default_params());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    pat = getenv("HY4_DUMP_PAT");
    cp.cb_eval = cb;
    dump_dir = getenv("HY4_DUMP_DIR");
    llama_context * ctx = llama_init_from_model(m, cp);
    std::vector<llama_token> toks;
    for (int i = 2; i < argc; ++i) toks.push_back(atoi(argv[i]));
    llama_batch b = llama_batch_get_one(toks.data(), (int) toks.size());
    if (llama_decode(ctx, b)) return 2;
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
