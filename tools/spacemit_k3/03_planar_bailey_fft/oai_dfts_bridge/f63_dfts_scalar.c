/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "f63_dfts_scalar.c must be compiled -march=rv64gc -fno-tree-vectorize"
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const int k_sizes[73] = {
  12, 16, 24, 32, 36, 48, 60, 64, 72, 96,
  108, 120, 128, 144, 180, 192, 216, 240, 256, 288,
  300, 324, 360, 384, 432, 480, 512, 540, 576, 600,
  648, 720, 768, 864, 900, 960, 972, 1024, 1080, 1152,
  1200, 1296, 1440, 1500, 1536, 1620, 1728, 1800, 1920, 1944,
  2048, 2160, 2304, 2400, 2592, 2700, 2880, 2916, 3000, 3072,
  3240, 4096, 6144, 8192, 12288, 16384, 18432, 24576, 32768, 36864,
  49152, 65536, 98304
};

static inline int16_t sat_i16(float x) {
  int32_t v = (int32_t)lrintf(x);
  if (v > 32767) return 32767;
  if (v < -32768) return -32768;
  return (int16_t)v;
}

static void scalar_fft_pow2(int n, float *re, float *im, int sign) {
  int j = 0;
  for (int i = 1; i < n; i++) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      float tr = re[i], ti = im[i];
      re[i] = re[j]; im[i] = im[j];
      re[j] = tr; im[j] = ti;
    }
  }
  for (int len = 2; len <= n; len <<= 1) {
    int half = len >> 1;
    double ang = (double)sign * 2.0 * M_PI / (double)len;
    float wlen_r = (float)cos(ang), wlen_i = (float)sin(ang);
    for (int i = 0; i < n; i += len) {
      float wr = 1.0f, wi = 0.0f;
      for (int k = 0; k < half; k++) {
        float ur = re[i + k], ui = im[i + k];
        float vr = re[i + k + half] * wr - im[i + k + half] * wi;
        float vi = re[i + k + half] * wi + im[i + k + half] * wr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[i + k + half] = ur - vr;
        im[i + k + half] = ui - vi;
        float nwr = wr * wlen_r - wi * wlen_i;
        wi = wr * wlen_i + wi * wlen_r;
        wr = nwr;
      }
    }
  }
}

static void run_scalar_dft(uint8_t sizeidx, const int16_t *in, int16_t *out, int sign) {
  if (sizeidx >= 73) abort();
  int n = k_sizes[sizeidx];
  float *re = (float *)malloc((size_t)n * sizeof(float));
  float *im = (float *)malloc((size_t)n * sizeof(float));
  for (int i = 0; i < n; i++) {
    re[i] = (float)in[2 * i];
    im[i] = (float)in[2 * i + 1];
  }
  float scale = (float)(1.0 / sqrt((double)n));
  if ((n & (n - 1)) == 0) {
    scalar_fft_pow2(n, re, im, sign);
    for (int i = 0; i < n; i++) {
      out[2 * i] = sat_i16(re[i] * scale);
      out[2 * i + 1] = sat_i16(im[i] * scale);
    }
  } else {
    for (int k = 0; k < n; k++) {
      double sr = 0.0, si = 0.0;
      for (int m = 0; m < n; m++) {
        double a = (double)sign * 2.0 * M_PI * (double)((k * m) % n) / (double)n;
        double ca = cos(a), sa = sin(a);
        sr += (double)re[m] * ca - (double)im[m] * sa;
        si += (double)re[m] * sa + (double)im[m] * ca;
      }
      out[2 * k] = sat_i16((float)(sr * scale));
      out[2 * k + 1] = sat_i16((float)(si * scale));
    }
  }
  free(re);
  free(im);
}

void dft_implementation(uint8_t sizeidx, int16_t *input, int16_t *output, unsigned char scale_flag) {
  (void)scale_flag;
  run_scalar_dft(sizeidx, input, output, -1);
}

void idft_implementation(uint8_t sizeidx, int16_t *input, int16_t *output, unsigned char scale_flag) {
  (void)scale_flag;
  run_scalar_dft(sizeidx, input, output, 1);
}
