// Harness for the oracle's repacked 4x8 GEMM path -- what a batched prompt
// hits for every 2-D (repacked) Q8_0 weight, e.g. the engram projections.
// Quantizes the same 4 activation rows two ways and runs both kernels:
//   ggml_quantize_mat_q8_0_4x8  -- the interleaved quantizer the tiled path
//                                  feeds the gemm (4 rows in one q8_0x4 group)
//   quantize_row_q8_0           -- the plain per-row quantizer the gemv tails
//                                  get, also what single-token decode uses
//   ggml_gemm_q8_0_4x8_q8_0     -- the batched kernel on the interleaved data
//   ggml_gemv_q8_0_4x8_q8_0     -- the single-row kernel on the plain rows
// usage: gemm_q8 NB ACTS.bin WEIGHTSX4.bin Q4X8.bin ROWS.bin GEMM.bin GEMV.bin
//   ACTS.bin: 4 rows of NB*32 f32. WEIGHTSX4.bin: 2 tiles of NB q8_0x4 blocks
//   (8 weight rows, rows 4x..4x+4 in tile x). Q4X8.bin/ROWS.bin: quantized
//   activations (interleaved / plain). GEMM.bin: 4x8 f32. GEMV.bin: 4x8 f32.
#include "ggml.h"
#include <cstdio>
#include <cstdlib>

extern "C" {
void ggml_quantize_mat_q8_0_4x8(const float * x, void * vy, int64_t k);
void quantize_row_q8_0(const float * x, void * y, int64_t k);
void ggml_gemm_q8_0_4x8_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy,
                             int nr, int nc);
void ggml_gemv_q8_0_4x8_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy,
                             int nr, int nc);
}

static unsigned char acts[4 * 8192 * 4]; // f32
static unsigned char wx4[8 * 8192];      // 2 tiles of NB q8_0x4 blocks

int main(int argc, char ** argv) {
    if (argc < 8) return 2;
    const int nb = atoi(argv[1]);
    const int k = nb * 32;

    FILE * f = fopen(argv[2], "rb");
    if (!f || fread(acts, 1, 4 * k * 4, f) != (size_t)(4 * k * 4)) return 3;
    fclose(f);
    f = fopen(argv[3], "rb");
    if (!f || fread(wx4, 1, 2 * nb * 136, f) != 2 * (size_t) nb * 136) return 3;
    fclose(f);

    static unsigned char q4x8[4 * 8192], rows[4 * 8192];
    ggml_quantize_mat_q8_0_4x8((const float *) acts, q4x8, k);       // 4 rows -> NB q8_0x4
    for (int r = 0; r < 4; r++) {
        quantize_row_q8_0((const float *) acts + r * k, rows + r * nb * 34, k);
    }

    f = fopen(argv[4], "wb"); fwrite(q4x8, 1, nb * 136, f); fclose(f);
    f = fopen(argv[5], "wb"); fwrite(rows, 1, 4 * nb * 34, f); fclose(f);

    static float gemm[4 * 8], gemv[4 * 8];
    ggml_gemm_q8_0_4x8_q8_0(k, gemm, 8, wx4, q4x8, 4, 8);
    for (int r = 0; r < 4; r++) {
        ggml_gemv_q8_0_4x8_q8_0(k, gemv + r * 8, 8, wx4, rows + r * nb * 34, 1, 8);
    }

    f = fopen(argv[6], "wb"); fwrite(gemm, 4, 32, f); fclose(f);
    f = fopen(argv[7], "wb"); fwrite(gemv, 4, 32, f); fclose(f);
    printf("gemm  row0: %.9g %.9g %.9g %.9g\n", gemm[0], gemm[1], gemm[2], gemm[3]);
    printf("gemv  row0: %.9g %.9g %.9g %.9g\n", gemv[0], gemv[1], gemv[2], gemv[3]);
    return 0;
}
