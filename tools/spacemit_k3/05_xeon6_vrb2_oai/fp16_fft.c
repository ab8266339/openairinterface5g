/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "radio_fp16.h"
#include "PHY/MODULATION/nr_modulation.h"
#include <pthread.h>
#include <stdio.h>
_Alignas(64) rx_half rx_grid[NANT][NSYM][PAD], rx_channel[NANT][NSYM][PAD];
unsigned rx_fft_count, rx_est_count, rx_sym_count;
static pthread_once_t once=PTHREAD_ONCE_INIT;
static rx_half tw[FFT_N],radix4[3][FFT_N];
static __m512i shuffle[4];
static __m512h small_tw[4];
static int reverse_index[PAD];
static void plan(void){
  for(int span=FFT_N;span>=2;span/=2){
    int m=span/2;
    for(int j=0;j<m;j++){
      double angle=-2.0*M_PI*j/span;
      tw[m+j]=(rx_half){cos(angle),sin(angle)};
    }
  }
  for(int m=FFT_N/4;m>=16;m/=4)
    for(int power=1;power<=3;power++) for(int k=0;k<m;k++){
      double a=-2.0*M_PI*k*power/(4*m);
      radix4[power-1][m+k]=(rx_half){cos(a),sin(a)};
    }
  for(int k=0;k<4;k++){
    int m=1<<k,index[16]; rx_half w[16];
    for(int j=0;j<16;j++){index[j]=j^m; w[j]=tw[m+(j&(m-1))];}
    shuffle[k]=_mm512_loadu_si512(index); small_tw[k]=load_half(w);
  }
  for(int j=0;j<PAD;j++){
    unsigned f=(j+FFT_N-ACTIVE/2)%FFT_N,rev=0;
    for(int b=0;b<12;b++){rev=2*rev+(f&1); f>>=1;}
    reverse_index[j]=rev;
  }
}
static void transform(const c16_t *src,rx_half buf[FFT_N]){
  for(int j=0;j<FFT_N;j+=16)store_half(buf+j,c16_scaled(src+j,1.0f/8192));
  for(int m=FFT_N/4;m>=16;m/=4){
    for(int base=0;base<FFT_N;base+=4*m)for(int k=0;k<m;k+=16){
      rx_half *p=buf+base+k;
      __m512h a=load_half(p), b=load_half(p+m), c=load_half(p+2*m), d=load_half(p+3*m);
      __m512h e=_mm512_add_ph(a,c), o=_mm512_add_ph(b,d);
      __m512h f=_mm512_sub_ph(a,c), g=_mm512_sub_ph(b,d);
      // Multiply g by -i: (im, -re).
      __m512h rot=(__m512h)_mm512_xor_si512(_mm512_rol_epi32((__m512i)g,16),_mm512_set1_epi32((int)0x80000000u));
      store_half(p,_mm512_add_ph(e,o));
      store_half(p+m,_mm512_fmul_pch(_mm512_sub_ph(e,o),load_half(radix4[1]+m+k)));
      store_half(p+2*m,_mm512_fmul_pch(_mm512_add_ph(f,rot),load_half(radix4[0]+m+k)));
      store_half(p+3*m,_mm512_fmul_pch(_mm512_sub_ph(f,rot),load_half(radix4[2]+m+k)));
    }
  }
  // One complex number occupies two FP16 lanes.
  const unsigned hi[]={0xcccccccc,0xf0f0f0f0,0xff00ff00,0xffff0000};
  for(int j=0;j<FFT_N;j+=16){
    __m512h a=load_half(buf+j);
    for(int k=3;k>=0;k--){
      __m512h b=(__m512h)_mm512_permutexvar_epi32(shuffle[k],(__m512i)a);
      __m512h diff=_mm512_fmul_pch(_mm512_sub_ph(b,a),small_tw[k]);
      a=(__m512h)_mm512_mask_blend_epi16(hi[k],(__m512i)_mm512_add_ph(a,b),(__m512i)diff);
    }
    store_half(buf+j,a);
  }
}
void fp16_front(c16_t **in,c16_t **out,const NR_DL_FRAME_PARMS *fp,int antennas,int slot,int offset,enum nr_Link link,bool used[]){
  AssertFatal(antennas==4 && fp->ofdm_symbol_size==FFT_N && fp->N_RB_UL==273 && fp->symbols_per_slot==14,"unsupported FP16 FFT geometry\n");
  pthread_once(&once,plan);
  _Alignas(64) rx_half buf[FFT_N];
  for(int s=0;s<NSYM;s++) if(used[s]){
    int begin=get_samples_slot_timestamp(fp,slot)+get_samples_symbol_timestamp(fp,slot,s)
      +get_samples_symbol_duration(fp,slot,s,1)-FFT_N-fp->nb_prefix_samples/fp->ofdm_offset_divisor;
    AssertFatal(begin>=0 && begin+FFT_N<=fp->samples_per_frame,"input outside frame\n");
    c16_t scalar=fp->symbol_rotation[link][(slot%fp->slots_per_subframe)*NSYM+s];
    rx_half cs={(float)scalar.r/32768,-(float)scalar.i/32768};
    uint32_t bits; memcpy(&bits,&cs,4);
    __m512h rot=(__m512h)_mm512_set1_epi32(bits);
    _Alignas(64) rx_half phases[PAD];
    for(int k=0;k<ACTIVE;k+=16){
      int left=ACTIVE-k;
      __m512i shifts=_mm512_maskz_loadu_epi32(left>=16?0xffff:(1u<<left)-1,fp->timeshift_symbol_rotation+k);
      store_half(phases+k,_mm512_fmul_pch(rot,_mm512_mul_ph(_mm512_cvtepi16_ph(shifts),_mm512_set1_ph(1.0f/32768))));
    }
    for(int a=0;a<NANT;a++){
      transform(in[a]+begin,buf);
      for(int k=0;k<ACTIVE;k+=16){
        __m512i idx=_mm512_loadu_si512(reverse_index+k);
        __m512h val=(__m512h)_mm512_i32gather_epi32(idx,buf,4);
        val=_mm512_fmul_pch(val,load_half(phases+k));
        store_half(&rx_grid[a][s][k],val);
        _mm512_storeu_si512(out[a]+offset+s*FFT_N+k,to_fixed(_mm512_mul_ph(val,_mm512_set1_ph(128))));
      }
      rx_fft_count++;
    }
  }
}

