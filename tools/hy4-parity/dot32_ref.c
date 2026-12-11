// ggml_vec_dot_f32 of two f32 vectors, through a one-row mul_mat on the
// oracle's library. The function itself is not exported.
//
// usage: dot32_ref INPUT.bin      (two N-element little-endian f32 vectors)
// Prints the result's bits as one hex word. Used by gen_kernel_fixtures.py.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    static float buf[8192];
    FILE * f = fopen(argv[1], "rb");
    if (!f) return 3;
    const size_t bytes = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    if (bytes == 0 || bytes % 8) return 3;
    const int n = (int) (bytes / 8);
    const float * x = buf;
    const float * y = buf + n;

    ggml_init_params ip = { 16 * 1024 * 1024, NULL, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor * v = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(w->data, x, 4 * n);
    memcpy(v->data, y, 4 * n);
    ggml_tensor * o = ggml_mul_mat(ctx, w, v);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);

    ggml_backend_t be = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), NULL);
    ggml_backend_cpu_set_n_threads(be, 1);
    ggml_backend_graph_compute(be, gf);

    unsigned bits;
    memcpy(&bits, o->data, 4);
    printf("%08x\n", bits);
    return 0;
}
