/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F64_D3_FE_MIMO_ABI_H
#define F64_D3_FE_MIMO_ABI_H

#include <stdint.h>
#include <stddef.h>

#define D3_N_SYMS 12

/*
 * SISO High-PHY FE inputs:
 * - rx_grid: [12][2 * n_re] int16_t interleaved Q15 IQ
 * - ta_rot:  [2 * n_re] int16_t interleaved Q15 phase de-rotation phasor (|c| ~ 8192)
 * - dmrs_pilots: [2 * (n_re / 2)] int16_t interleaved Q15 comb-2 DMRS pilots at even REs
 * - qm: 2 (QPSK), 4 (16QAM), 6 (64QAM), 8 (256QAM)
 * - sigma2: noise variance in normalized constellation units (e.g. 0.01f)
 * - out_llr: [12 * n_re * qm] int8_t Gray-coded Max-Log soft LLRs
 */
typedef void (*d3_siso_fe_fn)(int n_re, int qm, float sigma2,
                              const int16_t *rx_grid, const int16_t *ta_rot,
                              const int16_t *dmrs_pilots, int8_t *out_llr,
                              float *work_f32);

/*
 * 4x4 UL-MIMO Linear MMSE Equalization:
 * - H_prb_re, H_prb_im: [n_prb * 16] float (row-major 4x4: rx r=0..3, layer l=0..3: idx = p*16 + r*4 + l)
 * - y_re, y_im: [12][4][n_re] planar float received subcarriers (n_re = 12 * n_prb)
 * - W_prb_re, W_prb_im: [n_prb * 16] float computed MMSE weights (idx = p*16 + l*4 + r)
 * - xhat_re, xhat_im: [12][4][n_re] planar float equalized layers
 */
typedef struct {
    d3_siso_fe_fn siso_fe;
    void (*mimo_step1_weights)(int n_prb, float sigma2,
                               const float *H_re, const float *H_im,
                               float *W_re, float *W_im);
    void (*mimo_step2_apply)(int n_prb,
                             const float *W_re, const float *W_im,
                             const float *y_re, const float *y_im,
                             float *xhat_re, float *xhat_im,
                             float *work_f32);
} d3_ops_t;

void d3_scalar_fill_ops(d3_ops_t *ops);
void d3_mimo_ref_fp64(int n_prb, double sigma2,
                      const float *H_re, const float *H_im,
                      const float *y_re, const float *y_im,
                      double *W_re_ref, double *W_im_ref,
                      double *xhat_re_ref, double *xhat_im_ref);

#endif /* F64_D3_FE_MIMO_ABI_H */
