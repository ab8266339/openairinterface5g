/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

static inline __m512h split_input(const c16_t *p,int off){
  if(off<=1008) return c16_scaled(p+off,1.f/256);
  c16_t wrap[16];for(int i=0;i<16;i++)wrap[i]=p[(off+i)&1023];
  return c16_scaled(wrap,1.f/256);
}
/* Traverse the three or four occupied quadrants together.  The twiddle at j
   already includes the occupied-band frequency shift. This keeps natural
   order in the destination without a scratch spectrum and another pass. */
static void combine_streams(void *arg){
  const struct fft_probe_job *job=arg; int a=job->antenna;
  for(int s=job->lo;s<job->hi;s++){
    const c16_t *input[4];
    for(int r=0;r<4;r++){
      int lane=4*a+r;
      input[r]=(const c16_t*)fft_out[2*s+lane/8]+(lane%8)*1024;
    }
    for(int j=0;j<1024;j+=16){
      int off=(FFT_N-ACTIVE/2+j)&1023;
      __m512h x0=split_input(input[0],off);
      __m512h x1=_mm512_fmul_pch(split_input(input[1],off),load_half(split_tw[1]+j));
      __m512h x2=_mm512_fmul_pch(split_input(input[2],off),load_half(split_tw[2]+j));
      __m512h x3=_mm512_fmul_pch(split_input(input[3],off),load_half(split_tw[3]+j));
      __m512h even=_mm512_add_ph(x0,x2), odd=_mm512_add_ph(x1,x3);
      __m512h d=_mm512_sub_ph(x0,x2), e=_mm512_sub_ph(x1,x3);
      __m512h rot=(__m512h)_mm512_xor_si512(_mm512_rol_epi32((__m512i)e,16),_mm512_set1_epi32((int)0x80000000u));
      __m512h z[4]={_mm512_add_ph(even,odd),_mm512_add_ph(d,rot),_mm512_sub_ph(even,odd),_mm512_sub_ph(d,rot)};
      for(int q=0;q<4 && j+1024*q<ACTIVE;q++){
        int k=j+1024*q;
        __m512h v=_mm512_fmul_pch(z[q],load_half(job->source[a].phases[s]+k));
        store_half(rx_grid[a][s]+k,v);
        _mm512_storeu_si512(job->source[a].out+s*FFT_N+k,to_fixed(_mm512_mul_ph(v,_mm512_set1_ph(128))));
      }
    }
  }
}
static void pack_contiguous(void *arg){
  const struct fft_probe_job *job=arg; int a=job->antenna;
  const __m512i p01=_mm512_setr_epi32(0,4,8,12,16,20,24,28,1,5,9,13,17,21,25,29);
  const __m512i p23=_mm512_add_epi32(p01,_mm512_set1_epi32(2));
  for(int s=job->lo;s<job->hi;s++){
    uint32_t *dst=fft_in[2*s+a/2]+(a%2)*4096;
    const c16_t *p=job->source[a].in+job->source[a].begins[s];
    for(int k=0;k<1024;k+=16,p+=64){
      __m512i x=_mm512_loadu_si512(p),y=_mm512_loadu_si512(p+16),z=_mm512_loadu_si512(p+32),t=_mm512_loadu_si512(p+48);
      __m512i ab=_mm512_permutex2var_epi32(x,p01,y), cd=_mm512_permutex2var_epi32(z,p01,t);
      _mm512_storeu_si512(dst+k,_mm512_shuffle_i32x4(ab,cd,0x44));
      _mm512_storeu_si512(dst+1024+k,_mm512_shuffle_i32x4(ab,cd,0xee));
      ab=_mm512_permutex2var_epi32(x,p23,y);cd=_mm512_permutex2var_epi32(z,p23,t);
      _mm512_storeu_si512(dst+2048+k,_mm512_shuffle_i32x4(ab,cd,0x44));
      _mm512_storeu_si512(dst+3072+k,_mm512_shuffle_i32x4(ab,cd,0xee));
    }
  }
}

