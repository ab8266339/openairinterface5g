/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F64_D2_FFT_ABI_H
#define F64_D2_FFT_ABI_H

#include <stdint.h>
#include <stddef.h>

#define D2_FFT_MAGIC 0x46363402u

typedef struct {
    _Alignas(64) float w1r[32][32];
    float w1i[32][32];
    float wc32[32];
    float ws32[32];
    float r2wr[1024];
    float r2wi[1024];
    float r4w1r[1024];
    float r4w1i[1024];
    float r4w2r[1024];
    float r4w2i[1024];
    float r4w3r[1024];
    float r4w3i[1024];
    uint32_t magic;
    int32_t n;
    int32_t sign;
    float scale;
    uint8_t pad[48];
} d2_bailey_plan_t;

typedef struct {
    int n;
    int log2n;
    int sign;
    float scale;
    uint16_t bitrev[4096];
    float tw_r[2048];
    float tw_i[2048];
    float buf_r[4096];
    float buf_i[4096];
} d2_scalar_plan_t;

int d2_bailey_plan_init(d2_bailey_plan_t *p, int n, int sign);
int d2_scalar_fft_init(d2_scalar_plan_t *p, int n, int sign);
void d2_scalar_fft_run(d2_scalar_plan_t *p, const int16_t *in_iq, int16_t *out_iq);
void d2_scalar_fft_slot14(d2_scalar_plan_t *p, const int16_t *in_slot, int16_t *out_slot);
void d2_ref_dft_fp64(int n, int sign, const int16_t *in_iq, double *out_re, double *out_im);

typedef struct {
    void *(*create)(int n, int sign);
    void (*run_one)(void *h, const int16_t *in_iq, int16_t *out_iq);
    void (*run_slot14)(void *h, const int16_t *in_slot, int16_t *out_slot);
    void (*destroy)(void *h);
} d2_fftw_ops_t;

typedef struct {
    int (*run_one)(const d2_bailey_plan_t *p, const int16_t *in_iq, int16_t *out_iq, float *tcm_scratch);
    int (*run_slot14)(const d2_bailey_plan_t *p, const int16_t *in_slot, int16_t *out_slot, float *tcm_scratch);
} d2_bailey_ops_t;

#endif /* F64_D2_FFT_ABI_H */
