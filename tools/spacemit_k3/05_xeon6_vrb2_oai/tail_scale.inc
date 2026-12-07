/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Keep the original float scale and signed saturation, with unconditional
   full-vector accesses for the interior and one bounded tail. */
static inline __m256i scale32(__m512i v,__m512 sf,__m512i lo,__m512i hi,__m512i shift){
  __m512 fa=_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(v)));
  __m512 fb=_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v,1)));
  __m256i a=_mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(fa,sf)));
  __m256i b=_mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(fb,sf)));
  __m512i z=_mm512_inserti64x4(_mm512_castsi256_si512(a),b,1);
  return _mm512_cvtsepi16_epi8(_mm512_max_epi16(lo,_mm512_min_epi16(hi,_mm512_mullo_epi16(z,shift))));
}
static void scale_blocked(const int16_t *src,int n,uint8_t *out,int bits,int dec){
  const int padded=(n+7)&~7,full=padded&~31,vmax=(1<<(bits-1))-1;
  __m512i a=_mm512_set1_epi16(1),b=a,c=a,d=a;
  int i=0;
  for(;i+128<=full;i+=128){
    a=_mm512_max_epi16(a,_mm512_abs_epi16(_mm512_loadu_si512(src+i)));
    b=_mm512_max_epi16(b,_mm512_abs_epi16(_mm512_loadu_si512(src+i+32)));
    c=_mm512_max_epi16(c,_mm512_abs_epi16(_mm512_loadu_si512(src+i+64)));
    d=_mm512_max_epi16(d,_mm512_abs_epi16(_mm512_loadu_si512(src+i+96)));
  }
  a=_mm512_max_epi16(_mm512_max_epi16(a,b),_mm512_max_epi16(c,d));
  for(;i<full;i+=32)a=_mm512_max_epi16(a,_mm512_abs_epi16(_mm512_loadu_si512(src+i)));
  __mmask32 mask=((uint32_t)1<<(padded-full))-1;
  if(mask)a=_mm512_max_epi16(a,_mm512_abs_epi16(_mm512_maskz_loadu_epi16(mask,src+full)));
  int16_t t[32];_mm512_storeu_si512(t,a);int mx=1;
  for(int j=0;j<32;j++)if(t[j]>mx)mx=t[j];
  float range=(float)vmax/(1<<dec);
  __m512 sf=_mm512_set1_ps(mx<range?1.f:range/(float)mx);
  __m512i lo=_mm512_set1_epi16(-vmax),hi=_mm512_set1_epi16(vmax),shift=_mm512_set1_epi16(1<<dec);
  for(i=0;i<full;i+=32)_mm256_storeu_si256((__m256i*)(out+i),scale32(_mm512_loadu_si512(src+i),sf,lo,hi,shift));
  if(mask)_mm256_mask_storeu_epi8(out+full,mask,scale32(_mm512_maskz_loadu_epi16(mask,src+full),sf,lo,hi,shift));
  memset(out+padded,0,8);
}
