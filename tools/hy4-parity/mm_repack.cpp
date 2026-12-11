// mul_mat of one F32 column against a 2-D weight in the oracle's CPU_REPACK
// buffer (weight repacking on, as in a default build).
//
// usage: mm_repack TYPE K ROWS WEIGHTS.bin ACT.bin OUT.bin [plain]
//   TYPE   q4_K | q6_K | q8_0      K    elements per row (multiple of the block)
//   WEIGHTS.bin  ROWS rows of raw ggml block bytes      ACT.bin  K f32 values
//   plain        use the ordinary CPU buffer instead, i.e. the non-repacked kernels
// Writes ROWS f32 outputs. Used by gen_kernel_fixtures.py and for isolating a
// single expert row (see README.md, "Isolating one kernel").
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s TYPE K ROWS WEIGHTS ACT OUT [plain]\n", argv[0]);
        return 2;
    }
    const std::string tname = argv[1];
    const int64_t K = atoll(argv[2]);
    const int64_t ROWS = atoll(argv[3]);
    const bool plain = argc > 7;

    ggml_type type = GGML_TYPE_Q4_K;
    if (tname == "q6_K") type = GGML_TYPE_Q6_K;
    if (tname == "q8_0") type = GGML_TYPE_Q8_0;

    const size_t row = ggml_row_size(type, K);
    std::vector<uint8_t> w(row * ROWS), act((size_t) K * 4);
    FILE * f = fopen(argv[4], "rb");
    if (!f || fread(w.data(), 1, w.size(), f) != w.size()) { fprintf(stderr, "bad weights\n"); return 3; }
    fclose(f);
    f = fopen(argv[5], "rb");
    if (!f || fread(act.data(), 1, act.size(), f) != act.size()) { fprintf(stderr, "bad act\n"); return 3; }
    fclose(f);

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    if (!plain) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu);
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        buft = get_extra(cpu)[0];
    }

    ggml_init_params np = { ggml_tensor_overhead() * 4, NULL, true };
    ggml_context * wctx = ggml_init(np);
    ggml_tensor * wt = ggml_new_tensor_2d(wctx, type, K, ROWS);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    if (!wbuf) { fprintf(stderr, "weight alloc failed\n"); return 4; }
    ggml_backend_tensor_set(wt, w.data(), 0, w.size());

    ggml_init_params gp = { 128 * 1024 * 1024, NULL, false };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * xx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    memcpy(xx->data, act.data(), K * 4);
    ggml_tensor * out = ggml_mul_mat(ctx, wt, xx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backend = ggml_backend_dev_init(cpu, NULL);
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_backend_graph_compute(backend, gf);

    f = fopen(argv[6], "wb");
    fwrite(out->data, 4, ROWS, f);
    fclose(f);
    return 0;
}
