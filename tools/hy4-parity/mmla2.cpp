// ggml_vec_dot_q8_0_q8_0 with nrc=2: the 2x2 MMLA tile llama.cpp uses for
// matmuls whose activation-column count is even (e.g. the batched prefill).
//
// usage: mmla2 N X.bin Y.bin OUT.bin
//   X.bin: two rows of N-element Q8_0 blocks (weights); Y.bin: two rows of
//   N-element Q8_0 blocks (activations). OUT.bin: four f32 values
//   [x0*y0, x1*y0, x0*y1, x1*y1].
//
// Verified arithmetic (Python model vs this harness, seed 11): per block, an
// exact integer dot per (weight row, activation row) pair, scaled by
// f16(dx)*f16(dy), accumulated into one f32 per output with a rounded
// multiply-add -- the oracle's compiler leaves `vmlaq_f32` unfused here, like
// every other kernel in this stack.
#include "ggml.h"
#include <cstdio>
#include <cstdlib>

extern "C" void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx,
                                       const void * vy, size_t by, int nrc);

int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    const int n = atoi(argv[1]);           // elements per row; multiple of 32
    const int nb = n / 32;
    const int xrow = nb * 34, yrow = nb * 34;
    static unsigned char x[2 * 8192], y[2 * 8192];
    float out[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    FILE * f = fopen(argv[2], "rb");
    if (!f || fread(x, 1, 2 * xrow, f) != 2 * (size_t) xrow) return 3;
    fclose(f);
    f = fopen(argv[3], "rb");
    if (!f || fread(y, 1, 2 * yrow, f) != 2 * (size_t) yrow) return 3;
    fclose(f);
    ggml_vec_dot_q8_0_q8_0(n, out, 2 /* float stride between the two result rows */,
                           x, xrow, y, yrow, 2);
    f = fopen(argv[4], "wb");
    fwrite(out, 4, 4, f);
    fclose(f);
    printf("mmla2 n=%d: x0*y0=%.9g x0*y1=%.9g x1*y0=%.9g x1*y1=%.9g\n", n, out[0], out[1], out[2], out[3]);
    return 0;
}
