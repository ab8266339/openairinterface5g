/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

static _Alignas(64) rx_half channel_energy[PAD];
static void cache_energy(int symbol){
  for(int k=0;k<ACTIVE;k+=16){
    __m512h energy=_mm512_setzero_ph();
    for(int a=0;a<NANT;a++){
      __m512h h=load_half(rx_channel[a][symbol]+k);
      energy=_mm512_fcmadd_pch(h,h,energy);
    }
    __m512i real=_mm512_and_si512((__m512i)energy,_mm512_set1_epi32(65535));
    store_half(channel_energy+k,(__m512h)_mm512_or_si512(real,_mm512_slli_epi32(real,16)));
  }
}
static void demap_fp16(NR_gNB_PUSCH *pv,const nfapi_nr_pusch_pdu_t *p,int symbol,int shift,int16_t *llr,const int16_t *seq){
  const int ns=pv->ul_valid_re_per_slot[symbol], dmrs=__builtin_ctz(p->ul_dmrs_symb_pos);
  const int stride=symbol==dmrs?2:1, start=stride-1;
  const __m512i odd=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
  const __m512i dest=_mm512_setr_epi32(0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60);
  const __m512h scale=_mm512_set1_ph((_Float16)ldexpf(1.0f,14-shift));
  for(int j=0;j<ns;j+=16){
    __m512h z=_mm512_setzero_ph();
    for(int a=0;a<NANT;a++){
      const rx_half *yp=rx_grid[a][symbol]+start+stride*j,*hp=rx_channel[a][dmrs]+start+stride*j;
      __m512h y=stride==1?load_half(yp):(__m512h)_mm512_i32gather_epi32(odd,yp,4);
      __m512h h=stride==1?load_half(hp):(__m512h)_mm512_i32gather_epi32(odd,hp,4);
      z=_mm512_fcmadd_pch(y,h,z);
    }
    // Broadcast real channel energy to both components of each complex symbol.
    const rx_half *energy=channel_energy+start+stride*j;
    __m512h e=stride==1?load_half(energy):(__m512h)_mm512_i32gather_epi32(odd,energy,4);
    __m512h l1=_mm512_sub_ph(_mm512_mul_ph(e,_mm512_set1_ph(20106.0f/32768)),_mm512_abs_ph(z));
    __m512h l2=_mm512_sub_ph(_mm512_mul_ph(e,_mm512_set1_ph(10053.0f/32768)),_mm512_abs_ph(l1));
    __m512h l3=_mm512_sub_ph(_mm512_mul_ph(e,_mm512_set1_ph(5026.0f/32768)),_mm512_abs_ph(l2));
    __m512i q0=to_fixed(_mm512_mul_ph(z,scale));
    __mmask16 mask=ns-j>=16?0xffff:(1u<<(ns-j))-1;
    _mm512_mask_storeu_epi32(pv->rxdataF_comp[0]+symbol*((ACTIVE+15)&~15)+j,mask,q0);
    __m512i q1=to_fixed(_mm512_mul_ph(l1,scale)), q2=to_fixed(_mm512_mul_ph(l2,scale)), q3=to_fixed(_mm512_mul_ph(l3,scale));
    __m512i ab0=_mm512_unpacklo_epi32(q0,q1), ab1=_mm512_unpackhi_epi32(q0,q1);
    __m512i cd0=_mm512_unpacklo_epi32(q2,q3), cd1=_mm512_unpackhi_epi32(q2,q3);
    __m512i v0=_mm512_unpacklo_epi64(ab0,cd0), v1=_mm512_unpackhi_epi64(ab0,cd0);
    __m512i v2=_mm512_unpacklo_epi64(ab1,cd1), v3=_mm512_unpackhi_epi64(ab1,cd1);
    #define GROUP(n) _mm512_shuffle_i32x4(_mm512_shuffle_i32x4(v0,v1,(n)*85),_mm512_shuffle_i32x4(v2,v3,(n)*85),0x88)
    __m512i out[4]={GROUP(0),GROUP(1),GROUP(2),GROUP(3)};
    #undef GROUP
    for(int g=0;g<4 && j+4*g<ns;g++){
      int pos=8*(j+4*g), left=8*ns-pos;
      __mmask32 valid=left>=32?0xffffffffu:(1u<<left)-1u;
      __m512i signs=_mm512_maskz_loadu_epi16(valid,seq+pos);
      _mm512_mask_storeu_epi16(llr+pos,valid,_mm512_mullo_epi16(out[g],signs));
    }
  }
  __atomic_add_fetch(&rx_sym_count,1,__ATOMIC_RELAXED);
}

