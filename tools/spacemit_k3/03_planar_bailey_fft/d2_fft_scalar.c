/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "d2_fft_scalar.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include "d2_fft_abi.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

int d2_bailey_plan_init(d2_bailey_plan_t *p, int n, int sign) {
    if (!p || (((uintptr_t)p & 63u) != 0u)) return -1;
    if ((n != 1024 && n != 2048 && n != 4096) || (sign != -1 && sign != 1)) return -1;
    memset(p, 0, sizeof(*p));

    for (int k1 = 0; k1 < 32; k1++) {
        for (int n0 = 0; n0 < 32; n0++) {
            int prod = (k1 * n0) & 1023;
            double ang = (2.0 * M_PI * (double)prod) / 1024.0;
            p->w1r[k1][n0] = (float)cos(ang);
            p->w1i[k1][n0] = (float)((double)sign * sin(ang));
        }
    }
    for (int j = 0; j < 16; j++) {
        double ang = (2.0 * M_PI * (double)j) / 32.0;
        p->wc32[j] = (float)cos(ang);
        p->ws32[j] = (float)((double)sign * sin(ang));
    }
    if (n == 2048) {
        for (int q = 0; q < 1024; q++) {
            double ang = (2.0 * M_PI * (double)q) / 2048.0;
            p->r2wr[q] = (float)cos(ang);
            p->r2wi[q] = (float)((double)sign * sin(ang));
        }
        p->scale = (float)(1.0 / sqrt(2048.0));
    } else if (n == 4096) {
        for (int k = 0; k < 1024; k++) {
            double a1 = (2.0 * M_PI * (double)k) / 4096.0;
            double a2 = (2.0 * M_PI * (double)(2 * k)) / 4096.0;
            double a3 = (2.0 * M_PI * (double)(3 * k)) / 4096.0;
            p->r4w1r[k] = (float)cos(a1);
            p->r4w1i[k] = (float)((double)sign * sin(a1));
            p->r4w2r[k] = (float)cos(a2);
            p->r4w2i[k] = (float)((double)sign * sin(a2));
            p->r4w3r[k] = (float)cos(a3);
            p->r4w3i[k] = (float)((double)sign * sin(a3));
        }
        p->scale = 0.015625f; /* exact 1/64 = 1/sqrt(4096) */
    } else {
        p->scale = 0.03125f;  /* exact 1/32 = 1/sqrt(1024) */
    }
    p->n = n;
    p->sign = sign;
    p->magic = D2_FFT_MAGIC;
    return 0;
}

int d2_scalar_fft_init(d2_scalar_plan_t *p, int n, int sign) {
    if (!p || (n != 1024 && n != 2048 && n != 4096) || (sign != -1 && sign != 1)) return -1;
    memset(p, 0, sizeof(*p));
    p->n = n;
    p->sign = sign;
    p->log2n = (n == 1024) ? 10 : ((n == 2048) ? 11 : 12);
    p->scale = (float)(1.0 / sqrt((double)n));
    for (int i = 0; i < n; i++) {
        int x = i, r = 0;
        for (int b = 0; b < p->log2n; b++) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        p->bitrev[i] = (uint16_t)r;
    }
    for (int k = 0; k < n / 2; k++) {
        double ang = (2.0 * M_PI * (double)k) / (double)n;
        p->tw_r[k] = (float)cos(ang);
        p->tw_i[k] = (float)((double)sign * sin(ang));
    }
    return 0;
}

static inline int16_t sat_i16_rne(float v) {
    long iv = lrintf(v);
    if (iv > 32767L) iv = 32767L;
    if (iv < -32768L) iv = -32768L;
    return (int16_t)iv;
}

void d2_scalar_fft_run(d2_scalar_plan_t *p, const int16_t *in_iq, int16_t *out_iq) {
    const int n = p->n;
    float *br = p->buf_r;
    float *bi = p->buf_i;
    for (int i = 0; i < n; i++) {
        uint16_t j = p->bitrev[i];
        br[i] = (float)in_iq[2 * j];
        bi[i] = (float)in_iq[2 * j + 1];
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; j++) {
                float wr = p->tw_r[j * step];
                float wi = p->tw_i[j * step];
                float ur = br[i + j];
                float ui = bi[i + j];
                float vr = br[i + j + half];
                float vi = bi[i + j + half];
                float tr = vr * wr - vi * wi;
                float ti = vr * wi + vi * wr;
                br[i + j] = ur + tr;
                bi[i + j] = ui + ti;
                br[i + j + half] = ur - tr;
                bi[i + j + half] = ui - ti;
            }
        }
    }
    float sc = p->scale;
    for (int i = 0; i < n; i++) {
        out_iq[2 * i]     = sat_i16_rne(br[i] * sc);
        out_iq[2 * i + 1] = sat_i16_rne(bi[i] * sc);
    }
}

void d2_scalar_fft_slot14(d2_scalar_plan_t *p, const int16_t *in_slot, int16_t *out_slot) {
    int stride = 2 * p->n;
    for (int s = 0; s < 14; s++) {
        d2_scalar_fft_run(p, in_slot + s * stride, out_slot + s * stride);
    }
}

void d2_ref_dft_fp64(int n, int sign, const int16_t *in_iq, double *out_re, double *out_im) {
    int log2n = (n == 1024) ? 10 : ((n == 2048) ? 11 : 12);
    for (int i = 0; i < n; i++) {
        int x = i, r = 0;
        for (int b = 0; b < log2n; b++) { r = (r << 1) | (x & 1); x >>= 1; }
        out_re[i] = (double)in_iq[2 * r];
        out_im[i] = (double)in_iq[2 * r + 1];
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; j++) {
                double ang = (2.0 * M_PI * (double)j) / (double)len;
                double wr = cos(ang);
                double wi = (double)sign * sin(ang);
                double ur = out_re[i + j], ui = out_im[i + j];
                double vr = out_re[i + j + half], vi = out_im[i + j + half];
                double tr = vr * wr - vi * wi;
                double ti = vr * wi + vi * wr;
                out_re[i + j] = ur + tr;
                out_im[i + j] = ui + ti;
                out_re[i + j + half] = ur - tr;
                out_im[i + j + half] = ui - ti;
            }
        }
    }
    double sc = 1.0 / sqrt((double)n);
    for (int i = 0; i < n; i++) {
        out_re[i] *= sc;
        out_im[i] *= sc;
    }
}
