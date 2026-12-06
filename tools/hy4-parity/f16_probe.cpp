// Probe: does the oracle's llamafile_sgemm handle F16 x F32 (and at which n)?
// Decides whether batched F16-weight matmuls leave the vec_dot path.
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

int main() {
    static _Float16 a[64 * 256];
    static float b[64 * 256];
    float out[64 * 64] = { 0 };
    for (int i = 0; i < 64 * 256; i++) a[i] = _Float16(0.25f);
    for (int i = 0; i < 64 * 256; i++) b[i] = 0.5f;
    Params p{ 0, 1, 0, nullptr, nullptr, false };
    for (int n = 1; n <= 8; n++) {
        memset(out, 0, sizeof(out));
        bool ok = llamafile_sgemm((const struct ggml_compute_params *) &p, 4, n, 256,
                                  a, 256, b, 256, out, 4,
                                  GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_F32);
        printf("F16xF32 n=%d -> %s%s\n", n, ok ? "handled" : "rejected",
               ok ? " (first outs: %.9g %.9g)" : "");
        if (ok) printf("                %.9g %.9g\n", (double) out[0], (double) out[1]);
    }
    return 0;
}
