// T=4 race: (a) nrc=1 per-row, (b) nrc=2 tiles with activation rows = (head0, head1)
#include "ggml.h"
#include <cstdio>
extern "C" void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx,
                                       const void * vy, size_t by, int nrc);
extern "C" void quantize_row_q8_0(const float * x, void * y, int64_t k);
int main(int argc, char ** argv) {
    static unsigned char kb[512 * 204], qh[32 * 204];
    static float qn[32 * 192], out1[512], out2[512];
    FILE * f = fopen(argv[1], "rb");
    if (!f || fread(kb, 1, sizeof(kb), f) != sizeof(kb)) return 3;
    fclose(f);
    f = fopen(argv[2], "rb");   // 32 heads x 192 f32, token 0
    if (!f || fread(qn, 4, 32 * 192, f) != 32 * 192) return 3;
    fclose(f);
    for (int h = 0; h < 32; h++) quantize_row_q8_0(qn + h * 192, qh + h * 204, 192);
    // (a) nrc=1 per row vs head 0
    for (int r = 0; r < 512; r++)
        ggml_vec_dot_q8_0_q8_0(192, &out1[r], 0, kb + r * 204, 204, qh, 204, 1);
    // (b) nrc=2 tiles: weight pair (2i,2i+1) x activation pair (head0, head1)
    for (int wp = 0; wp < 256; wp++) {
        float o[4] = { 0 };
        ggml_vec_dot_q8_0_q8_0(192, o, 2, kb + (2 * wp) * 204, 204, qh, 204, 2);
        out2[2 * wp + 0] = o[0];   // w0 . head0
        out2[2 * wp + 1] = o[1];   // w1 . head0
    }
    f = fopen(argv[3], "wb"); fwrite(out1, 4, 512, f); fclose(f);
    f = fopen(argv[4], "wb"); fwrite(out2, 4, 512, f); fclose(f);
    return 0;
}
