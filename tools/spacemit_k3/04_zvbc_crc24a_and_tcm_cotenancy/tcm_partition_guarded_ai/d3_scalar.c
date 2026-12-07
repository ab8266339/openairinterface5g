/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "d3_scalar.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include "d3_fe_mimo_abi.h"
#include <math.h>
#include <string.h>

#define D3_Q_SCALE  (1.0f / 8192.0f)
#define D3_LLR_GAIN 24.0f

static inline int8_t f32_to_llr8(float v) {
    long q = lrintf(v * D3_LLR_GAIN);
    if (q > 127L) q = 127L;
    if (q < -127L) q = -127L;
    return (int8_t)q;
}

static void d3_scalar_siso_fe(int n_re, int qm, float sigma2,
                              const int16_t *rx_grid, const int16_t *ta_rot,
                              const int16_t *dmrs_pilots, int8_t *out_llr,
                              float *work_f32) {
    int n_pil = n_re / 2;
    float *hr   = work_f32;
    float *hi   = hr + n_re;
    float *eq_r = hi + n_re;
    float *eq_i = eq_r + n_re;
    float *tar  = eq_i + n_re;
    float *tai  = tar + n_re;

    /* 1. Comb-2 DMRS Linear Channel Interpolation + Equalizer Weight */
    for (int m = 0; m < n_pil; m++) {
        float pr0 = (float)dmrs_pilots[2 * m]     * D3_Q_SCALE;
        float pi0 = (float)dmrs_pilots[2 * m + 1] * D3_Q_SCALE;
        hr[2 * m] = pr0;
        hi[2 * m] = pi0;
        if (m + 1 < n_pil) {
            float pr1 = (float)dmrs_pilots[2 * (m + 1)]     * D3_Q_SCALE;
            float pi1 = (float)dmrs_pilots[2 * (m + 1) + 1] * D3_Q_SCALE;
            hr[2 * m + 1] = 0.5f * (pr0 + pr1);
            hi[2 * m + 1] = 0.5f * (pi0 + pi1);
        } else {
            hr[2 * m + 1] = pr0;
            hi[2 * m + 1] = pi0;
        }
    }
    for (int k = 0; k < n_re; k++) {
        float mag2 = hr[k] * hr[k] + hi[k] * hi[k] + sigma2;
        float inv  = 1.0f / mag2;
        eq_r[k] =  hr[k] * inv;
        eq_i[k] = -hi[k] * inv;
        tar[k]  =  (float)ta_rot[2 * k]     * D3_Q_SCALE;
        tai[k]  = -(float)ta_rot[2 * k + 1] * D3_Q_SCALE; /* conj(ta_rot) */
    }

    const float d_pam = (qm == 2) ? 0.70710678f :
                        (qm == 4) ? 0.31622777f :
                        (qm == 6) ? 0.15430335f : 0.07669650f;
    const float th2 = 2.0f * d_pam;
    const float th4 = 4.0f * d_pam;
    const float th8 = 8.0f * d_pam;

    /* 2-4. Per-symbol Phase De-rotation + Channel Compensation + Gray Max-Log Demapper */
    for (int s = 0; s < D3_N_SYMS; s++) {
        float ang = 0.05f * (float)s;
        float cfo_r = cosf(ang), cfo_i = -sinf(ang);
        const int16_t *rxs = rx_grid + (size_t)s * (size_t)(2 * n_re);
        int8_t *dst = out_llr + (size_t)s * (size_t)(n_re * qm);

        for (int k = 0; k < n_re; k++) {
            float yr = (float)rxs[2 * k]     * D3_Q_SCALE;
            float yi = (float)rxs[2 * k + 1] * D3_Q_SCALE;
            /* Phase de-rotation: y * conj(ta[k]) * cfo[s] */
            float pr = tar[k] * cfo_r - tai[k] * cfo_i;
            float pi = tar[k] * cfo_i + tai[k] * cfo_r;
            float dr = yr * pr - yi * pi;
            float di = yr * pi + yi * pr;
            /* Channel compensation */
            float zr = dr * eq_r[k] - di * eq_i[k];
            float zi = dr * eq_i[k] + di * eq_r[k];

            int8_t *o = dst + k * qm;
            if (qm == 2) {
                o[0] = f32_to_llr8(zr);
                o[1] = f32_to_llr8(zi);
            } else if (qm == 4) {
                o[0] = f32_to_llr8(zr);
                o[1] = f32_to_llr8(zi);
                o[2] = f32_to_llr8(th2 - fabsf(zr));
                o[3] = f32_to_llr8(th2 - fabsf(zi));
            } else if (qm == 6) {
                float u1r = th4 - fabsf(zr);
                float u1i = th4 - fabsf(zi);
                o[0] = f32_to_llr8(zr);
                o[1] = f32_to_llr8(zi);
                o[2] = f32_to_llr8(u1r);
                o[3] = f32_to_llr8(u1i);
                o[4] = f32_to_llr8(th2 - fabsf(u1r));
                o[5] = f32_to_llr8(th2 - fabsf(u1i));
            } else {
                float u1r = th8 - fabsf(zr);
                float u1i = th8 - fabsf(zi);
                float u2r = th4 - fabsf(u1r);
                float u2i = th4 - fabsf(u1i);
                o[0] = f32_to_llr8(zr);
                o[1] = f32_to_llr8(zi);
                o[2] = f32_to_llr8(u1r);
                o[3] = f32_to_llr8(u1i);
                o[4] = f32_to_llr8(u2r);
                o[5] = f32_to_llr8(u2i);
                o[6] = f32_to_llr8(th2 - fabsf(u2r));
                o[7] = f32_to_llr8(th2 - fabsf(u2i));
            }
        }
    }
}

/* 4x4 Hermitian Cholesky MMSE weight solver: W = (H^H H + sigma2 I)^(-1) H^H */
static void d3_scalar_mimo_step1(int n_prb, float sigma2,
                                 const float *H_re, const float *H_im,
                                 float *W_re, float *W_im) {
    for (int p = 0; p < n_prb; p++) {
        const float *hr = H_re + p * 16;
        const float *hi = H_im + p * 16;
        float gr[4][4], gi[4][4];
        float lr[4][4], li[4][4];
        memset(lr, 0, sizeof(lr));
        memset(li, 0, sizeof(li));

        /* G = H^H * H + sigma2 * I */
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j <= i; j++) {
                float sr = (i == j) ? sigma2 : 0.0f;
                float si = 0.0f;
                for (int r = 0; r < 4; r++) {
                    /* conj(H[r,i]) * H[r,j] */
                    float a = hr[r * 4 + i], b = -hi[r * 4 + i];
                    float c = hr[r * 4 + j], d =  hi[r * 4 + j];
                    sr += a * c - b * d;
                    si += a * d + b * c;
                }
                gr[i][j] = sr;
                gi[i][j] = (i == j) ? 0.0f : si;
            }
        }

        /* Cholesky G = L * L^H */
        for (int j = 0; j < 4; j++) {
            float diag = gr[j][j];
            for (int k = 0; k < j; k++) {
                diag -= lr[j][k] * lr[j][k] + li[j][k] * li[j][k];
            }
            float ljj = sqrtf(diag);
            float inv_ljj = 1.0f / ljj;
            lr[j][j] = ljj;
            for (int i = j + 1; i < 4; i++) {
                float sr = gr[i][j], si = gi[i][j];
                for (int k = 0; k < j; k++) {
                    /* subtract L[i,k] * conj(L[j,k]) */
                    sr -= lr[i][k] * lr[j][k] + li[i][k] * li[j][k];
                    si -= li[i][k] * lr[j][k] - lr[i][k] * li[j][k];
                }
                lr[i][j] = sr * inv_ljj;
                li[i][j] = si * inv_ljj;
            }
        }

        /* Forward solve L * Z = H^H (where (H^H)[i, r] = conj(H[r, i])) */
        float zr[4][4], zi[4][4];
        for (int r = 0; r < 4; r++) {
            for (int i = 0; i < 4; i++) {
                float sr =  hr[r * 4 + i];
                float si = -hi[r * 4 + i];
                for (int k = 0; k < i; k++) {
                    sr -= lr[i][k] * zr[k][r] - li[i][k] * zi[k][r];
                    si -= lr[i][k] * zi[k][r] + li[i][k] * zr[k][r];
                }
                float inv = 1.0f / lr[i][i];
                zr[i][r] = sr * inv;
                zi[i][r] = si * inv;
            }
            /* Backward solve L^H * W[:, r] = Z[:, r] */
            for (int i = 3; i >= 0; i--) {
                float sr = zr[i][r], si = zi[i][r];
                for (int k = i + 1; k < 4; k++) {
                    /* subtract conj(L[k, i]) * W[k, r] */
                    float ar = lr[k][i], ai = -li[k][i];
                    float br = W_re[p * 16 + k * 4 + r], bi = W_im[p * 16 + k * 4 + r];
                    sr -= ar * br - ai * bi;
                    si -= ar * bi + ai * br;
                }
                float inv = 1.0f / lr[i][i];
                W_re[p * 16 + i * 4 + r] = sr * inv;
                W_im[p * 16 + i * 4 + r] = si * inv;
            }
        }
    }
}

static void d3_scalar_mimo_step2(int n_prb,
                                 const float *W_re, const float *W_im,
                                 const float *y_re, const float *y_im,
                                 float *xhat_re, float *xhat_im,
                                 float *work_f32) {
    (void)work_f32;
    int n_re = 12 * n_prb;
    for (int s = 0; s < D3_N_SYMS; s++) {
        const float *ysr = y_re + (size_t)s * 4u * (size_t)n_re;
        const float *ysi = y_im + (size_t)s * 4u * (size_t)n_re;
        float *xsr = xhat_re + (size_t)s * 4u * (size_t)n_re;
        float *xsi = xhat_im + (size_t)s * 4u * (size_t)n_re;

        for (int p = 0; p < n_prb; p++) {
            const float *wr = W_re + p * 16;
            const float *wi = W_im + p * 16;
            int k0 = p * 12;
            for (int sc = 0; sc < 12; sc++) {
                int k = k0 + sc;
                float yr0 = ysr[0 * n_re + k], yi0 = ysi[0 * n_re + k];
                float yr1 = ysr[1 * n_re + k], yi1 = ysi[1 * n_re + k];
                float yr2 = ysr[2 * n_re + k], yi2 = ysi[2 * n_re + k];
                float yr3 = ysr[3 * n_re + k], yi3 = ysi[3 * n_re + k];
                for (int l = 0; l < 4; l++) {
                    float acc_r = wr[l*4+0]*yr0 - wi[l*4+0]*yi0
                                + wr[l*4+1]*yr1 - wi[l*4+1]*yi1
                                + wr[l*4+2]*yr2 - wi[l*4+2]*yi2
                                + wr[l*4+3]*yr3 - wi[l*4+3]*yi3;
                    float acc_i = wr[l*4+0]*yi0 + wi[l*4+0]*yr0
                                + wr[l*4+1]*yi1 + wi[l*4+1]*yr1
                                + wr[l*4+2]*yi2 + wi[l*4+2]*yr2
                                + wr[l*4+3]*yi3 + wi[l*4+3]*yr3;
                    xsr[l * n_re + k] = acc_r;
                    xsi[l * n_re + k] = acc_i;
                }
            }
        }
    }
}

void d3_scalar_fill_ops(d3_ops_t *ops) {
    ops->siso_fe = d3_scalar_siso_fe;
    ops->mimo_step1_weights = d3_scalar_mimo_step1;
    ops->mimo_step2_apply = d3_scalar_mimo_step2;
}

void d3_mimo_ref_fp64(int n_prb, double sigma2,
                      const float *H_re, const float *H_im,
                      const float *y_re, const float *y_im,
                      double *W_re_ref, double *W_im_ref,
                      double *xhat_re_ref, double *xhat_im_ref) {
    int n_re = 12 * n_prb;
    for (int p = 0; p < n_prb; p++) {
        const float *hr = H_re + p * 16;
        const float *hi = H_im + p * 16;
        double gr[4][4], gi[4][4], lr[4][4] = {{0}}, li[4][4] = {{0}};
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j <= i; j++) {
                double sr = (i == j) ? sigma2 : 0.0, si = 0.0;
                for (int r = 0; r < 4; r++) {
                    double a = hr[r*4+i], b = -hi[r*4+i], c = hr[r*4+j], d = hi[r*4+j];
                    sr += a * c - b * d;
                    si += a * d + b * c;
                }
                gr[i][j] = sr;
                gi[i][j] = (i == j) ? 0.0 : si;
            }
        }
        for (int j = 0; j < 4; j++) {
            double diag = gr[j][j];
            for (int k = 0; k < j; k++) diag -= lr[j][k]*lr[j][k] + li[j][k]*li[j][k];
            double ljj = sqrt(diag);
            lr[j][j] = ljj;
            for (int i = j + 1; i < 4; i++) {
                double sr = gr[i][j], si = gi[i][j];
                for (int k = 0; k < j; k++) {
                    sr -= lr[i][k]*lr[j][k] + li[i][k]*li[j][k];
                    si -= li[i][k]*lr[j][k] - lr[i][k]*li[j][k];
                }
                lr[i][j] = sr / ljj;
                li[i][j] = si / ljj;
            }
        }
        double zr[4][4], zi[4][4];
        for (int r = 0; r < 4; r++) {
            for (int i = 0; i < 4; i++) {
                double sr = hr[r*4+i], si = -hi[r*4+i];
                for (int k = 0; k < i; k++) {
                    sr -= lr[i][k]*zr[k][r] - li[i][k]*zi[k][r];
                    si -= lr[i][k]*zi[k][r] + li[i][k]*zr[k][r];
                }
                zr[i][r] = sr / lr[i][i];
                zi[i][r] = si / lr[i][i];
            }
            for (int i = 3; i >= 0; i--) {
                double sr = zr[i][r], si = zi[i][r];
                for (int k = i + 1; k < 4; k++) {
                    double ar = lr[k][i], ai = -li[k][i];
                    double br = W_re_ref[p*16 + k*4 + r], bi = W_im_ref[p*16 + k*4 + r];
                    sr -= ar*br - ai*bi;
                    si -= ar*bi + ai*br;
                }
                W_re_ref[p*16 + i*4 + r] = sr / lr[i][i];
                W_im_ref[p*16 + i*4 + r] = si / lr[i][i];
            }
        }
    }
    for (int s = 0; s < D3_N_SYMS; s++) {
        const float *ysr = y_re + (size_t)s * 4u * (size_t)n_re;
        const float *ysi = y_im + (size_t)s * 4u * (size_t)n_re;
        double *xsr = xhat_re_ref + (size_t)s * 4u * (size_t)n_re;
        double *xsi = xhat_im_ref + (size_t)s * 4u * (size_t)n_re;
        for (int p = 0; p < n_prb; p++) {
            const double *wr = W_re_ref + p * 16;
            const double *wi = W_im_ref + p * 16;
            for (int sc = 0; sc < 12; sc++) {
                int k = p * 12 + sc;
                for (int l = 0; l < 4; l++) {
                    double ar = 0.0, ai = 0.0;
                    for (int r = 0; r < 4; r++) {
                        double yr = ysr[r * n_re + k], yi = ysi[r * n_re + k];
                        ar += wr[l*4+r]*yr - wi[l*4+r]*yi;
                        ai += wr[l*4+r]*yi + wi[l*4+r]*yr;
                    }
                    xsr[l * n_re + k] = ar;
                    xsi[l * n_re + k] = ai;
                }
            }
        }
    }
}
