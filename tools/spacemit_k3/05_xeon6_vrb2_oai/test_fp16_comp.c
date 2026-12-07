/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Numerical smoke test only; no timing or constant-filled signal buffers. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "r261_fp16_comp.h"

static uint32_t state=7;
static uint32_t rng(void) { state ^= state<<13; state ^= state>>17; state ^= state<<5; return state; }
static int16_t sat(int v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
int main(void) {
  int maxerr=0, bad=0; uint64_t sumsq=0, n=0;
  for (int k=0;k<100000;k++) {
    int16_t h[16],x[16],y[16];
    for (int i=0;i<16;i++) { h[i]=(int16_t)rng(); x[i]=(int16_t)rng(); }
    __m256i hv=_mm256_loadu_si256((const __m256i*)h), xv=_mm256_loadu_si256((const __m256i*)x);
    _mm256_storeu_si256((__m256i*)y,r261_fp16_conj_mul(hv,xv,15));
    for (int i=0;i<16;i+=2) {
      int64_t re=(int64_t)h[i]*x[i]+(int64_t)h[i+1]*x[i+1];
      int64_t im=(int64_t)h[i]*x[i+1]-(int64_t)h[i+1]*x[i];
      int16_t ref[2]={sat((int)floor((double)re/32768.0)),sat((int)floor((double)im/32768.0))};
      for (int j=0;j<2;j++) { int d=abs((int)y[i+j]-ref[j]); if (d>maxerr) maxerr=d; sumsq+=(uint64_t)d*d; n++; if (d>128) bad++; }
    }
  }
  printf("seed=7 samples=%llu max_abs_error=%d mse=%.6f over_128=%d\n",(unsigned long long)n,maxerr,(double)sumsq/n,bad);
  return bad ? 1 : 0;
}
