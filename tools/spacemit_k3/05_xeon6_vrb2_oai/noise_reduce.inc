/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Fold completed FFT power bands using this slot's granted PRB mask.
   Check the actual FFT destination and fall back for other symbol layouts. */
static bool reduce_noise_bands(const NR_DL_FRAME_PARMS *fp, const NR_gNB_COMMON *common,
                               int slot,int first,int count,uint32_t mask[14][MAX_BWP_SIZE],
                               int *used,unsigned out[4][273],unsigned *hits){
  if(fp->N_RB_UL!=273 || fp->nb_antennas_rx!=4 || fp->ofdm_symbol_size!=4096 ||
     first<0 || first+count>14) return false;
  for(int s=first;s<first+count;s++){
    int offset=((slot%RU_RX_SLOT_DEPTH)*fp->symbols_per_slot+s)*4096;
    if(s>=12)for(int a=0;a<4;a++)
      if(batch_noise_grid[a][s-12]!=common->rxdataF[a]+offset) return false;
    for(int rb=0;rb<273;rb+=16){
      __mmask16 valid=rb==272?1:0xffff;
      if(I0_SKIP_DC && rb==128)valid &= ~(1u<<8);
      __mmask16 free_rb=_mm512_mask_cmpeq_epi32_mask(valid,_mm512_maskz_loadu_epi32(valid,mask[s]+rb),_mm512_setzero_si512());
      if(!free_rb)continue;
      if(s<12)return false;
      __m512i prev=_mm512_maskz_loadu_epi32(free_rb,used+rb);
      _mm512_mask_storeu_epi32(used+rb,free_rb,_mm512_add_epi32(prev,_mm512_set1_epi32(1)));
      for(int a=0;a<4;a++){
        __m512i old=_mm512_maskz_loadu_epi32(free_rb,out[a]+rb);
        __m512i new_energy=_mm512_maskz_loadu_epi32(free_rb,batch_noise[a][s-12]+rb);
        _mm512_mask_storeu_epi32(out[a]+rb,free_rb,_mm512_add_epi32(old,new_energy));
      }
      *hits+=4*__builtin_popcount(free_rb);
    }
  }
  return true;
}
