// Call the oracle's tinyBLAS_Q0_ARM Q8_0xQ8_0 batched matmul through the
// exported llamafile_sgemm, the kernel llama.cpp uses for every Q8_0 matmul
// with >= 2 activation rows (the batched prefill). It shadows the nrc=2 MMLA
// tile in this build: llamafile is enabled, and its `n < 2` guard is what
// keeps single-token decode on the vec_dot kernels.
//
// usage: tinyblas_q8 M N NB A.bin B.bin OUT.bin
//   A.bin: M rows of NB Q8_0 blocks (weights, rows contiguous)
//   B.bin: N rows of NB Q8_0 blocks (activations, rows contiguous)
//   OUT.bin: M*N f32 in the kernel's order, out[j*M + i] = row_i(A) . row_j(B)
//
// ggml_compute_params is fabricated (ggml-cpu-impl.h): tinyBLAS only reads
// ith/nth, so a single-thread params is enough to pin the arithmetic.
#include "ggml.h"
#include <cstdio>
#include <cstdlib>

extern "C" bool llamafile_sgemm(const struct ggml_compute_params *, int64_t, int64_t, int64_t,
                                const void *, int64_t, const void *, int64_t, void *, int64_t,
                                int, int, int);

struct Params { // layout of ggml_compute_params (ggml-cpu-impl.h)
    int ith, nth;
    size_t wsize;
    void * wdata;
    void * threadpool;
    bool use_ref;
};

int main(int argc, char ** argv) {
    if (argc < 7) return 2;
    const int m = atoi(argv[1]);   // weight rows
    const int n = atoi(argv[2]);   // activation rows (>= 2, or llamafile bails)
    const int nb = atoi(argv[3]);  // Q8_0 blocks per row
    const size_t row = nb * 34;
    static unsigned char a[64 * 8192], b[64 * 8192];
    float out[64 * 64] = { 0 };

    FILE * f = fopen(argv[4], "rb");
    if (!f || fread(a, 1, m * row, f) != m * row) return 3;
    fclose(f);
    f = fopen(argv[5], "rb");
    if (!f || fread(b, 1, n * row, f) != n * row) return 3;
    fclose(f);

    Params p{ 0, 1, 0, nullptr, nullptr, false };
    bool ok = llamafile_sgemm((const struct ggml_compute_params *) &p, m, n, nb, a, nb, b, nb,
                              out, m, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F32);
    printf("llamafile_sgemm(m=%d n=%d nb=%d) -> %s\n", m, n, nb, ok ? "handled" : "REJECTED");
    if (!ok) return 1;

    f = fopen(argv[6], "wb");
    fwrite(out, 4, m * n, f);
    fclose(f);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) printf(" %.9g", out[j * m + i]);
        printf("\n");
    }
    return 0;
}
