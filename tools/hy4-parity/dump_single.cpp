// Dump every tensor of ONE single-token decode from the pinned llama.cpp oracle.
//
// usage: dump_single MODEL token...        (all tokens but the last are decoded silently,
//                                          one at a time; the last one is dumped)
// env:   HY4_DUMP_DIR=<dir>     where to write (required)
//        HY4_DUMP_PAT=<text>   only dump names containing this text (unset = all)
//
// F32 tensors are written as raw little-endian f32, `s0_<name>.bin`. F16 tensors
// (the KV cache) are widened to f32 first. For every `kv_cmpr-<il>` (the RMS norm of
// the `attn_kv_a_mqa` projection) the un-normalized 576-wide projection is written
// as `s0_kva_raw-<il>.bin`.
//
// This is the regime burn-vllm's Hy4 CPU path implements (see README.md). Every
// tensor is decoded alone and on one thread.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char * dump_dir = nullptr;
static const char * pat = nullptr;

static std::string safe_name(const char * name) {
    std::string safe(name);
    for (char & c : safe) {
        if (c == '/' || c == ' ' || c == '.') c = '_';
    }
    return safe;
}

static void write_f32(const char * name, const float * data, int64_t n) {
    const std::string path = std::string(dump_dir) + "/s0_" + name + ".bin";
    if (FILE * f = fopen(path.c_str(), "wb")) {
        fwrite(data, sizeof(float), n, f);
        fclose(f);
    }
}

static void write_f16_widened(const char * name, const ggml_fp16_t * data, int64_t n) {
    const std::string path = std::string(dump_dir) + "/s0_" + name + ".bin";
    if (FILE * f = fopen(path.c_str(), "wb")) {
        for (int64_t i = 0; i < n; ++i) {
            const float v = ggml_fp16_to_fp32(data[i]);
            fwrite(&v, sizeof(float), 1, f);
        }
        fclose(f);
    }
}

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (!t || !t->name) return true;
    const std::string name(t->name);
    const bool selected = pat && name.find(pat) != std::string::npos;
    if (ask) return selected;
    if (!selected || !dump_dir || !t->data) return true;

    // The raw kv_a projection only exists behind this norm: norm -> reshape ->
    // view -> the mul_mat output, which is the widest F32 tensor in that chain.
    if (name.rfind("kv_cmpr-", 0) == 0) {
        const ggml_tensor * raw = t->src[0];
        for (int depth = 0; depth < 4 && raw->src[0] && raw->src[0]->type == GGML_TYPE_F32 &&
                           raw->src[0]->data && ggml_nelements(raw->src[0]) >= ggml_nelements(raw);
             ++depth) {
            raw = raw->src[0];
        }
        if (raw && raw->data && raw->type == GGML_TYPE_F32) {
            const std::string out = "kva_raw-" + name.substr(8);
            write_f32(out.c_str(), (const float *) raw->data, ggml_nelements(raw));
        }
    }

    if (t->type == GGML_TYPE_F16) {
        write_f16_widened(safe_name(t->name).c_str(), (const ggml_fp16_t *) t->data, ggml_nelements(t));
    } else if (t->type == GGML_TYPE_F32) {
        write_f32(safe_name(t->name).c_str(), (const float *) t->data, ggml_nelements(t));
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL token...\n", argv[0]);
        return 1;
    }
    dump_dir = getenv("HY4_DUMP_DIR");
    pat = getenv("HY4_DUMP_PAT");
    if (!dump_dir || !pat) {
        fprintf(stderr, "set HY4_DUMP_DIR (and HY4_DUMP_PAT, may be empty)\n");
        return 1;
    }

    llama_backend_init();
    llama_model * m = llama_model_load_from_file(argv[1], llama_model_default_params());
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.cb_eval = cb;
    llama_context * ctx = llama_init_from_model(m, cp);

    std::vector<llama_token> toks;
    for (int i = 2; i < argc; ++i) toks.push_back(atoi(argv[i]));
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        int8_t quiet = 0;
        llama_batch b = llama_batch_get_one(&toks[i], 1);
        b.logits = &quiet;
        const char * keep = dump_dir;
        dump_dir = nullptr;
        const int rc = llama_decode(ctx, b);
        dump_dir = keep;
        if (rc) return 2;
    }
    int8_t loud = 1;
    llama_batch last = llama_batch_get_one(&toks.back(), 1);
    last.logits = &loud;
    const int rc = llama_decode(ctx, last);

    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return rc ? 2 : 0;
}
