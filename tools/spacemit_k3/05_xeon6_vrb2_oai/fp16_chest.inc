/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Pilot-domain LS and delay-aware type-1 comb interpolation. */
static void estimate_fp16(puschAntennaProc_t *job, int antenna, const c16_t *pilot, int *max_ch,
                          uint64_t *residual,int *count){
  const NR_DL_FRAME_PARMS *fp=job->frame_parms;
  const int s=job->symbol, pilots=ACTIVE/2;
  const rx_half *grid=rx_grid[antenna][s];
  rx_half *h=rx_channel[antenna][s];
  _Alignas(64) rx_half ls[PAD/2+32]={0}, aligned_ls[PAD/2+32]={0};
  _Alignas(64) c16_t delay_input[FFT_N]={0}, impulse[FFT_N];
  c16_t *mirror=(c16_t*)job->pusch_vars->ul_ch_estimates[antenna]+s*FFT_N;
  const __m512i evens=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
  const __m512i lo=_mm512_setr_epi32(0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
  const __m512i hi=_mm512_add_epi32(lo,_mm512_set1_epi32(8));
  __m512i peaks=_mm512_setzero_si512();
  for(int k=0;k<pilots;k+=16){
    __m512h y=(__m512h)_mm512_i32gather_epi32(evens,grid+2*k,4);
    __m512h v=_mm512_fmul_pch(y,c16_scaled(pilot+k,1.0f/32768));
    store_half(ls+k,v);
    __mmask16 mask=pilots-k>=16?0xffff:(1u<<(pilots-k))-1;
    __m512i fixed=_mm512_maskz_mov_epi32(mask,to_fixed(_mm512_mul_ph(v,_mm512_set1_ph(128))));
    peaks=_mm512_max_epi16(peaks,_mm512_abs_epi16(fixed));
    _mm512_storeu_si512(delay_input+2*k,_mm512_permutex2var_epi32(fixed,lo,fixed));
    _mm512_storeu_si512(delay_input+2*k+16,_mm512_permutex2var_epi32(fixed,hi,fixed));
  }
  int16_t peak[32]; _mm512_storeu_si512(peak,peaks);
  for(int k=0;k<32;k++) *max_ch=max(*max_ch,peak[k]);
  nr_est_delay(FFT_N,delay_input,impulse,job->delay);
  int delay=job->delay->est_delay;
  const c16_t *forward=fp->delay_table[get_delay_idx(delay,MAX_DELAY_COMP)];
  const c16_t *reverse=fp->delay_table[get_delay_idx(-delay,MAX_DELAY_COMP)];
  for(int k=0;k<pilots;k+=16){
    __m512i coeff=_mm512_i32gather_epi32(evens,forward+2*k,4);
    __m512h rotation=_mm512_mul_ph(_mm512_cvtepi16_ph(coeff),_mm512_set1_ph(1.0f/256));
    store_half(aligned_ls+k,_mm512_fmul_pch(load_half(ls+k),rotation));
  }
  aligned_ls[pilots]=aligned_ls[pilots-1];
  __m512i sum=_mm512_setzero_si512();
  for(int k=0;k<pilots;k+=16){
    __m512h u=load_half(aligned_ls+k);
    __m512h between=_mm512_mul_ph(_mm512_add_ph(u,load_half(aligned_ls+k+1)),_mm512_set1_ph(0.5));
    for(int b=0;b<2;b++){
      int j=2*k+b*16;
      __m512h v=(__m512h)_mm512_permutex2var_epi32((__m512i)u,b?hi:lo,(__m512i)between);
      v=_mm512_fmul_pch(v,c16_scaled(reverse+j,1.0f/256));
      store_half(h+j,v);
      __m512i z=to_fixed(_mm512_mul_ph(v,_mm512_set1_ph(128)));
      _mm512_storeu_si512(mirror+j,z);
      int rem=ACTIVE-j;
      __mmask16 valid=rem>=16?0xffff:rem<=0?0:(1u<<rem)-1;
      __m512i diff=_mm512_maskz_mov_epi32(valid,_mm512_sub_epi16(z,_mm512_loadu_si512(delay_input+j)));
      __m512i squares=_mm512_madd_epi16(diff,diff);
      sum=_mm512_add_epi64(sum,_mm512_cvtepu32_epi64(_mm512_castsi512_si256(squares)));
      sum=_mm512_add_epi64(sum,_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(squares,1)));
    }
  }
  *residual+=_mm512_reduce_add_epi64(sum);
  *count+=ACTIVE;
  __atomic_add_fetch(&rx_est_count,1,__ATOMIC_RELAXED);
}

