// One head of ggml_flash_attn_ext with sinks on given inputs, single thread.
// This is the kernel behind burn-vllm's Hy4 attention for single-token decode.
// usage: fa_kernel_one Q.f32 K.f16bits V.f16bits SINK.f32 NKV OUT.f32
//   Q: 576 f32 (query: [q_nope @ w_k_b | q_pe]);  K: NKV rows of 576 f16
//   ([kv_cmpr | rope]);  V: NKV rows of 512 f16 (the first 512 of each K row).
// Driven by gen_flash_fixtures.py.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdlib>

int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s Q K V SINK NKV OUT\n", argv[0]); return 2; }
    const int DK = 576, DV = 512, NKV = atoi(argv[5]);
    std::vector<float> q(DK), sinks(1);
    std::vector<uint16_t> k((size_t) DK * NKV), v((size_t) DV * NKV);
    FILE * f;
    auto rd = [](const char * p, void * dst, size_t bytes) -> bool {
        FILE * fp = fopen(p, "rb");
        if (!fp) return false;
        size_t got = fread(dst, 1, bytes, fp);
        fclose(fp);
        return got == bytes;
    };
    if (!rd(argv[1], q.data(), DK * 4) || !rd(argv[2], k.data(), k.size() * 2) ||
        !rd(argv[3], v.data(), v.size() * 2) || !rd(argv[4], sinks.data(), 4)) {
        fprintf(stderr, "input read failed\n");
        return 3;
    }

    ggml_init_params ip = { 256 * 1024 * 1024, NULL, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, 1, 1);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DK, NKV, 1);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DV, NKV, 1);
    ggml_tensor * tmask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 1);
    ggml_tensor * tsink = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    memcpy(tq->data, q.data(), DK * 4);
    memcpy(tk->data, k.data(), k.size() * 2);
    memcpy(tv->data, v.data(), v.size() * 2);
    memset(tmask->data, 0, ggml_nbytes(tmask));
    memcpy(tsink->data, sinks.data(), 4);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, tq, tk, tv, tmask, 1.0f / 16.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, tsink);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), NULL);
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_backend_graph_compute(backend, gf);

    f = fopen(argv[6], "wb");
    fwrite(out->data, 4, DV, f);
    fclose(f);
    return 0;
}
