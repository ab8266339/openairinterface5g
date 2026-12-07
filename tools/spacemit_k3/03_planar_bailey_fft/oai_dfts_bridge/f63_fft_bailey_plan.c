/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "f63_fft_bailey_plan.c must be compiled -march=rv64gc"
#endif

#include "f63_fft_v1024.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int f63_fft_v1024_plan_init(f63_fft_v1024_plan *plan, int n, int sign) {
  if (!plan || (((uintptr_t)plan & 63u) != 0u))
    return F63_FFT_V1024_EINVAL;
  if ((n != 1024 && n != 2048) || (sign != -1 && sign != 1))
    return F63_FFT_V1024_EINVAL;

  memset(plan, 0, sizeof(*plan));
  /* Store 32x32 Bailey twiddles W_1024^{sign * k1 * n0} in w1r/w1i (1024 floats = 4*256) */
  float *tw_re = &plan->w1r[0][0];
  float *tw_im = &plan->w1i[0][0];
  for (int k1 = 0; k1 < 32; k1++) {
    for (int n0 = 0; n0 < 32; n0++) {
      int prod = (k1 * n0) & 1023;
      double ang = (2.0 * M_PI * (double)prod) / 1024.0;
      tw_re[k1 * 32 + n0] = (float)cos(ang);
      tw_im[k1 * 32 + n0] = (float)((double)sign * sin(ang));
    }
  }
  /* Store 32-pt stage constants in w2r[0][0..15] (cos) and w2i[0][0..15] (sign*sin) for W_32^j */
  for (int j = 0; j < 16; j++) {
    double ang = (2.0 * M_PI * (double)j) / 32.0;
    plan->w2r[0][j] = (float)cos(ang);
    plan->w2i[0][j] = (float)((double)sign * sin(ang));
  }
  if (n == 2048) {
    for (int q = 0; q < 1024; q++) {
      double ang = (2.0 * M_PI * (double)q) / 2048.0;
      plan->r2wr[q] = (float)cos(ang);
      plan->r2wi[q] = (float)((double)sign * sin(ang));
    }
    plan->scale = (float)(1.0 / sqrt(2048.0));
  } else {
    plan->scale = 0.03125f; /* exact 1/sqrt(1024) = 1/32 */
  }
  plan->n = n;
  plan->sign = sign;
  plan->magic = (uint32_t)F63_FFT_V1024_MAGIC;
  return F63_FFT_V1024_OK;
}
