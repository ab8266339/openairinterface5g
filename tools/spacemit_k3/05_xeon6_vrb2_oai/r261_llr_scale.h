/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* AVX-512 candidate for the existing AAL dynamic LLR scaling semantics. */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
static inline void r261_llr_scaling(const int16_t *llr, int len, uint8_t *out, int8_t llr_size, int8_t llr_decimal)
{
  const int padded=(len+7)&~7;
  const int16_t vmax=(1<<(llr_size-1))-1;
  __m512i m=_mm512_set1_epi16(1);
  for(int i=0;i<padded;i+=32) {
    const int n=padded-i<32?padded-i:32;
    const __mmask32 k=n==32 ? (__mmask32)0xffffffffu : (__mmask32)((1u<<n)-1u);
    __m512i v=_mm512_maskz_loadu_epi16(k,llr+i);
    m=_mm512_max_epi16(m,_mm512_abs_epi16(v));
  }
  int16_t mm[32]; _mm512_storeu_si512(mm,m);
  int16_t maxabs=1;
  for(int i=0;i<32;i++) if(mm[i]>maxabs) maxabs=mm[i];
  float range=(float)vmax/(1<<llr_decimal);
  float scale=range/(float)maxabs;
  if(maxabs<range) scale=1.0f;
  __m512 sf=_mm512_set1_ps(scale);
  __m512i low=_mm512_set1_epi16(-vmax), high=_mm512_set1_epi16(vmax), shift=_mm512_set1_epi16(1<<llr_decimal);
  for(int i=0;i<padded;i+=32) {
    const int n=padded-i<32?padded-i:32;
    const __mmask32 k=n==32 ? (__mmask32)0xffffffffu : (__mmask32)((1u<<n)-1u);
    __m512i v=_mm512_maskz_loadu_epi16(k,llr+i);
    __m256i a=_mm512_castsi512_si256(v), b=_mm512_extracti64x4_epi64(v,1);
    __m512 fa=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a)),sf);
    __m512 fb=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(b)),sf);
    __m256i ia=_mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(fa));
    __m256i ib=_mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(fb));
    __m512i z=_mm512_inserti64x4(_mm512_castsi256_si512(ia),ib,1);
    z=_mm512_mullo_epi16(z,shift);
    z=_mm512_max_epi16(low,_mm512_min_epi16(high,z));
    __m256i packed=_mm512_cvtsepi16_epi8(z);
    _mm256_mask_storeu_epi8(out+i,k,packed);
  }
  memset(out+padded,0,8);
}
