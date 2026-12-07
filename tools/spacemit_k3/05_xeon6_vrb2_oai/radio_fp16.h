/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Isolated full-carrier ulsim receiver, 4096 FFT / 273 PRB, one layer. */
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include "PHY/defs_gNB.h"
typedef struct { _Float16 r,i; } rx_half;
enum { FFT_N=4096, ACTIVE=3276, PAD=3296, NANT=4, NSYM=14 };
extern rx_half rx_grid[NANT][NSYM][PAD];
extern rx_half rx_channel[NANT][NSYM][PAD];
extern unsigned rx_fft_count, rx_est_count, rx_sym_count;
static inline int full_rx(void){return getenv("R261_FULL_RX")!=NULL;}
static inline __m512h load_half(const rx_half *a){return _mm512_loadu_ph(a);}
static inline void store_half(rx_half *a,__m512h v){_mm512_storeu_ph(a,v);}
static inline __m512h c16_scaled(const c16_t *a,float factor){
  return _mm512_mul_ph(_mm512_cvtepi16_ph(_mm512_loadu_si512(a)),_mm512_set1_ph((_Float16)factor));
}
static inline __m512i to_fixed(__m512h v){
  return _mm512_cvtph_epi16(_mm512_min_ph(_mm512_set1_ph(32752),_mm512_max_ph(v,_mm512_set1_ph(-32752))));
}
void fp16_front(c16_t **in,c16_t **out,const NR_DL_FRAME_PARMS *fp,int antennas,int slot,int offset,enum nr_Link link,bool used[]);

