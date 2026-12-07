/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* This specialization uses the checked 273-PRB, single-DMRS, 1-layer profile only. */
static __m512h grouped_mrc(int symbol,int j,const __m512h h[4]){
  __m512h z=_mm512_setzero_ph();
  for(int a=0;a<4;a++)z=_mm512_fcmadd_pch(load_half(rx_grid[a][symbol]+j),h[a],z);
  return z;
}
static void grouped_symbols(void *arg){
  puschSymbolProc_t *r=arg;
  NR_gNB_PUSCH *v=r->pusch_vars;const nfapi_nr_pusch_pdu_t *p=r->rel15_ul;
  int first=r->startSymbol,stop=first+r->numSymbols,dmrs=__builtin_ctz(p->ul_dmrs_symb_pos);
  const int shift=v->log2_maxh+r->layers_attenuation;
  __m512h scale=_mm512_set1_ph((_Float16)ldexpf(1.0f,14-shift));
  const nr_uci_mapping_t *map=&r->map_uci[0];
  AssertFatal(r->numSymbols==3 && dmrs==0,"unexpected symbol group");
  for(int s=first;s<stop;s++)
    AssertFatal(!map->d_ack[s] && !map->d_csi1[s] && !map->d_csi2[s] && !r->ptrs_symb_pos && r->group_size==1 && v->ul_valid_re_per_slot[s]==(s==dmrs?ACTIVE/2:ACTIVE),"grouped demap layout");
  if(first==dmrs){
    demap_fp16(v,p,first,shift,v->ulsch_llrs+map->ulsch_offset[first],r->scrambling_sequences[0]+v->llr_offset[first]);
    first++;
  }
  for(int j=0;j<ACTIVE;j+=16){
    __m512h h[4];for(int a=0;a<4;a++)h[a]=load_half(rx_channel[a][dmrs]+j);
    __m512h e=load_half(channel_energy+j);
    for(int s=first;s<stop;s++){
      __m512h z=grouped_mrc(s,j,h);
      emit_soft(v,s,ACTIVE,j,scale,z,e,v->ulsch_llrs+map->ulsch_offset[s],r->scrambling_sequences[0]+v->llr_offset[s]);
    }
  }
  __atomic_add_fetch(&rx_sym_count,stop-first,__ATOMIC_RELAXED);
  completed_task_ans(r->ans);
}
struct band_job {puschSymbolProc_t *r;int lane,tile;};
static void band_symbols(void *opaque){
  struct band_job *job=opaque;puschSymbolProc_t *r=job->r;NR_gNB_PUSCH *v=r->pusch_vars;
  const nfapi_nr_pusch_pdu_t *p=r->rel15_ul;const nr_uci_mapping_t *map=&r->map_uci[0];
  const int shift=v->log2_maxh+r->layers_attenuation,blocks=(ACTIVE+31)/32;
  int lo=32*(blocks*job->lane/4),hi=min(ACTIVE,32*(blocks*(job->lane+1)/4));
  for(int s=0;s<12;s++)AssertFatal(!map->d_ack[s] && !map->d_csi1[s] && !map->d_csi2[s] && !r->ptrs_symb_pos && r->group_size==1 && v->ul_valid_re_per_slot[s]==(s==0?ACTIVE/2:ACTIVE),"band demap layout");
  for(int k=lo;k<hi;k+=job->tile){
    int end=min(hi,k+job->tile);
    energy_range(0,k,end);
    for(int s=0;s<12;s++){
      int stride=s==0?2:1;
      demap_range(v,p,s,shift,v->ulsch_llrs+map->ulsch_offset[s],r->scrambling_sequences[0]+v->llr_offset[s],k/stride,end/stride);
    }
  }
  completed_task_ans(r->ans);
}

