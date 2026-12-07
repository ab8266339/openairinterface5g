/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

static _Alignas(64) int16_t early_signs[301392+96];
static int cached_len=-1,cached_nid=-1,cached_rnti=-1;
void early_prepare_signs(const nfapi_nr_pusch_pdu_t *p,int n){
  AssertFatal(n==301392,"scrambling geometry");
  if(n!=cached_len || p->data_scrambling_id!=cached_nid || p->rnti!=cached_rnti){
    nr_codeword_unscrambling_init(early_signs,n,0,p->data_scrambling_id,p->rnti);
    cached_len=n;cached_nid=p->data_scrambling_id;cached_rnti=p->rnti;
  }
}
void early_prepare_energy(int lane){
  const int blocks=(ACTIVE+15)/16;
  energy_range(early_dmrs,16*(blocks*lane/4),16*(blocks*(lane+1)/4));
}
void early_bits(int lane,int lo,int hi){
  int shift=early_amplitude_shift();
  for(int s=lo;s<hi && s<12;s++){
    int n=early_pv->ul_valid_re_per_slot[s],first=0,end=n;
    if(early_mode==2){ if((s-lo)%4!=lane)continue; }
    else{
      int blocks=(n+15)/16;
      first=16*(blocks*lane/4);end=min(n,16*(blocks*(lane+1)/4));
    }
    demap_range(early_pv,early_grant,s,shift,early_pv->ulsch_llrs+early_offset[s],early_signs+early_offset[s],first,end);
  }
}

