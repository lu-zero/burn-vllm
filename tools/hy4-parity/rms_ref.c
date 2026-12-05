// ggml_rms_norm of [4096, 1, 1] with eps 1e-6 on the oracle's library: three
// squares that an f32 running sum collapses (16777216 + 1 + 1) but ggml's
// double accumulator keeps. Prints the three output bit patterns as hex words.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>

int main() {
    const int n = 3;
    const float eps = 1e-6f;
    const float x[3] = {4096.0f, 1.0f, 1.0f};
    ggml_init_params ip = { 256 * 1024 * 1024, NULL, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(t->data, x, 12);
    ggml_tensor * o = ggml_rms_norm(ctx, t, eps);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_t be = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), NULL);
    ggml_backend_cpu_set_n_threads(be, 1);
    ggml_backend_graph_compute(be, gf);
    const float * y = (const float *) o->data;
    for (int i = 0; i < n; i++) {
        unsigned bits;
        memcpy(&bits, &y[i], 4);
        printf("%08x%c", bits, i + 1 == n ? '\n' : ' ');
    }
    return 0;
}
