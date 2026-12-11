// nrc=1 per-row dot for ALL 5 tokens (the odd-T hypothesis)
#include "ggml.h"
#include <cstdio>
extern "C" void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx,
                                       const void * vy, size_t by, int nrc);
extern "C" void quantize_row_q8_0(const float * x, void * y, int64_t k);
int main(int argc, char ** argv) {
    static unsigned char kb[512 * 204], qb[5 * 204];
    static float qn[5 * 192], out[5 * 512] = { 0 };
    FILE * f = fopen(argv[1], "rb");
    if (!f || fread(kb, 1, sizeof(kb), f) != sizeof(kb)) return 3;
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f || fread(qn, 4, 5 * 192, f) != 5 * 192) return 3;
    fclose(f);
    for (int t = 0; t < 5; t++) quantize_row_q8_0(qn + t * 192, qb + t * 204, 192);
    for (int t = 0; t < 5; t++) {
        for (int r = 0; r < 512; r++) {
            ggml_vec_dot_q8_0_q8_0(192, &out[t * 512 + r], 0, kb + r * 204, 204,
                                   qb + t * 204, 204, 1);
        }
    }
    f = fopen(argv[3], "wb");
    fwrite(out, 4, 5 * 512, f);
    fclose(f);
    return 0;
}
