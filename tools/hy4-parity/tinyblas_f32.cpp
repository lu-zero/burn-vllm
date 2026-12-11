// Harness for the oracle's float tinyBLAS (llamafile_sgemm F32xF32) -- what a
// batched prompt (>= 4 activation rows) hits for every F32-weight matmul in
// the graph (MoE router, engram F32 projections). Requires a real threadpool:
// this kernel distributes tiles through it (unlike tinyBLAS_Q0_ARM).
// usage: tinyblas_f32 M N K A.bin B.bin OUT.bin
//   A.bin: M rows of K f32 (weights); B.bin: N rows of K f32 (activations)
//   OUT.bin: N*M f32, out[j*M + i] = row_i(A) . row_j(B)
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>

extern "C" bool llamafile_sgemm(const struct ggml_compute_params *, int64_t, int64_t, int64_t,
                                const void *, int64_t, const void *, int64_t, void *, int64_t,
                                int, int, int);

struct Params {
    int ith, nth;
    size_t wsize;
    void * wdata;
    void * threadpool;
    bool use_ref;
};

int main(int argc, char ** argv) {
    if (argc < 7) return 2;
    const int m = atoi(argv[1]);
    const int n = atoi(argv[2]);
    const int k = atoi(argv[3]);
    static float a[128 * 16384], b[128 * 16384], out[128 * 128];
    FILE * f = fopen(argv[4], "rb");
    if (!f || fread(a, 4, m * k, f) != (size_t) m * k) return 3;
    fclose(f);
    f = fopen(argv[5], "rb");
    if (!f || fread(b, 4, n * k, f) != (size_t) n * k) return 3;
    fclose(f);

    struct ggml_threadpool_params tp = ggml_threadpool_params_default(1);
    struct ggml_threadpool * pool = ggml_threadpool_new(&tp);
    Params p{ 0, 1, 0, nullptr, pool, false };
    bool ok = llamafile_sgemm((const struct ggml_compute_params *) &p, m, n, k,
                              a, k, b, k, out, m, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32);
    ggml_threadpool_free(pool);
    printf("llamafile_sgemm(F32 m=%d n=%d k=%d) -> %s\n", m, n, k, ok ? "handled" : "REJECTED");
    if (!ok) return 1;

    f = fopen(argv[6], "wb");
    fwrite(out, 4, m * n, f);
    fclose(f);
    return 0;
}
