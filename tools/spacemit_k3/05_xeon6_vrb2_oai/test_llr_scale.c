/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "r261_llr_scale.h"
static uint32_t state=7;
static uint32_t rng(void) {state^=state<<13; state^=state>>17; state^=state<<5; return state;}
static void reference(const int16_t *llr,int len,uint8_t *out,int bits,int dec) {
  int16_t mx=(1<<(bits-1))-1, mn=-mx, maxabs=1;
  __m128i v=_mm_set1_epi16(1);
  for(int i=0;i<len;i+=8) v=_mm_max_epi16(v,_mm_abs_epi16(_mm_loadu_si128((const __m128i*)(llr+i))));
  int16_t tmp[8]; _mm_storeu_si128((__m128i*)tmp,v);
  for(int i=0;i<8;i++) if(tmp[i]>maxabs) maxabs=tmp[i];
  float range=(float)mx/(1<<dec), scale=range/(float)maxabs;
  if(maxabs<range) scale=1.0f;
  __m128 sf=_mm_set1_ps(scale);
  for(int i=0;i<len;i+=8) {
    __m128i x=_mm_loadu_si128((const __m128i*)(llr+i));
    __m128i a=_mm_cvtepi16_epi32(x), b=_mm_cvtepi16_epi32(_mm_srli_si128(x,8));
    a=_mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(a),sf));
    b=_mm_cvtps_epi32(_mm_mul_ps(_mm_cvtepi32_ps(b),sf));
    __m128i z=_mm_packs_epi32(a,b);
    z=_mm_mullo_epi16(z,_mm_set1_epi16(1<<dec));
    z=_mm_max_epi16(_mm_set1_epi16(mn),_mm_min_epi16(_mm_set1_epi16(mx),z));
    _mm_storeu_si128((__m128i*)(out+i),_mm_packs_epi16(z,_mm_setzero_si128()));
  }
}
int main(void) {
  enum {N=25408}; int16_t *x=malloc(N*sizeof(*x)); uint8_t *a=malloc(N),*b=malloc(N);
  if(!x||!a||!b) return 2;
  uint64_t compared=0;
  for(int k=0;k<10000;k++) {
    int len=1+(rng()%25344), dec=rng()%5, bits=6+(rng()%3), small=rng()&1;
    for(int i=0;i<N;i++) x[i]=small ? (int16_t)((int)(rng()%201)-100) : (int16_t)rng();
    memset(a,0xaa,N); memset(b,0xaa,N);
    reference(x,len,a,bits,dec); r261_llr_scaling(x,len,b,bits,dec);
    int total=((len+7)&~7)+8;
    for(int i=0;i<total;i++,compared++) if(a[i]!=b[i]) {printf("FAIL case=%d len=%d dec=%d bits=%d index=%d ref=%u got=%u\n",k,len,dec,bits,i,a[i],b[i]); return 1;}
  }
  printf("seed=7 cases=10000 compared=%llu bit_exact=yes\n",(unsigned long long)compared);
  free(x);free(a);free(b);return 0;
}
