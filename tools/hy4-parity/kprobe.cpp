// Race the two candidate Q8_0 kernels on REAL layer-0 k_b data (head 0):
// (a) llamafile_sgemm (tinyBLAS_Q0_ARM) with m=512, n=5, k=192
// (b) ggml_vec_dot_q8_0_q8_0: nrc=2 MMLA tiles for token pairs (0,1),(2,3),
//     nrc=1 plain dot for the odd token 4 tail
// usage: kprobe KB.bin QNOPE.bin LL.bin VD.bin
//   KB.bin: 512 weight rows of 6 Q8_0 blocks (head 0, 204 B/row)
//   QNOPE.bin: 5 rows of 192 f32
#include "ggml.h"
#include <cstdio>
#include <cstdlib>

extern "C" bool llamafile_sgemm(const struct ggml_compute_params *, int64_t, int64_t, int64_t,
                                const void *, int64_t, const void *, int64_t, void *, int64_t,
                                int, int, int);
extern "C" void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx,
                                       const void * vy, size_t by, int nrc);
extern "C" void quantize_row_q8_0(const float * x, void * y, int64_t k);

struct Params {
    int ith, nth;
    size_t wsize;
    void * wdata;
    void * threadpool;
    bool use_ref;
};

int main(int argc, char ** argv) {
    if (argc < 5) return 2;
    static unsigned char kb[512 * 204];
    static float qn[5 * 192];
    static unsigned char qb[5 * 204];
    FILE * f = fopen(argv[1], "rb");
    if (!f || fread(kb, 1, sizeof(kb), f) != sizeof(kb)) return 3;
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f || fread(qn, 4, 5 * 192, f) != 5 * 192) return 3;
    fclose(f);
    for (int t = 0; t < 5; t++) quantize_row_q8_0(qn + t * 192, qb + t * 204, 192);

    // (a) llamafile
    static float c_ll[512 * 5];
    Params p{ 0, 1, 0, nullptr, nullptr, false };
    bool ok = llamafile_sgemm((const struct ggml_compute_params *) &p, 512, 5, 192 / 32,
                              kb, 6, qb, 6, c_ll, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                              GGML_TYPE_F32);
    printf("llamafile -> %s\n", ok ? "handled" : "REJECTED");
    f = fopen(argv[3], "wb");
    fwrite(c_ll, 4, 512 * 5, f);
    fclose(f);

    // (b) vec_dot tiles: token pairs (0,1),(2,3) via nrc=2, token 4 via nrc=1
    static float c_vd[512 * 5] = { 0 };
    static const int tpairs[2][2] = { { 0, 1 }, { 2, 3 } };
    for (int wp = 0; wp < 512 / 2; wp++) {
        for (int tp = 0; tp < 2; tp++) {
            float out[4] = { 0 };
            ggml_vec_dot_q8_0_q8_0(192, out, 2,
                                   kb + (2 * wp) * 204, 204,
                                   qb + tpairs[tp][0] * 204, 204, 2);
            // slot order: [w0*t0, w1*t0, w0*t1, w1*t1]
            c_vd[(tpairs[tp][0] + 0) * 512 + 2 * wp + 0] = out[0];
            c_vd[(tpairs[tp][0] + 0) * 512 + 2 * wp + 1] = out[1];
            c_vd[(tpairs[tp][1] + 0) * 512 + 2 * wp + 0] = out[2];
            c_vd[(tpairs[tp][1] + 0) * 512 + 2 * wp + 1] = out[3];
        }
        float s1 = 0;
        ggml_vec_dot_q8_0_q8_0(192, &s1, 0, kb + (2 * wp) * 204, 204, qb + 4 * 204, 204, 1);
        c_vd[4 * 512 + 2 * wp + 0] = s1;
        float s2 = 0;
        ggml_vec_dot_q8_0_q8_0(192, &s2, 0, kb + (2 * wp + 1) * 204, 204, qb + 4 * 204, 204, 1);
        c_vd[4 * 512 + 2 * wp + 1] = s2;
    }
    f = fopen(argv[4], "wb");
    fwrite(c_vd, 4, 512 * 5, f);
    fclose(f);
    printf("vec_dot tiles done\n");
    return 0;
}
