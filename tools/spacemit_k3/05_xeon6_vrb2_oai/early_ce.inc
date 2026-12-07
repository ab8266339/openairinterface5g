/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Single live TB in this isolated receiver. Publish the actual grant inside the service timer. */
int early_mode, early_dmrs;
static int early_slot,early_active;
static PHY_VARS_gNB *early_gnb;
NR_gNB_PUSCH *early_pv;
const nfapi_nr_pusch_pdu_t *early_grant;
static c16_t early_pilot[3280] __attribute__((aligned(64)));
struct early_result { _Alignas(64) delay_t delay; int peak,count; uint64_t noise; unsigned ready; };
static struct early_result antenna_result[4];
int early_offset[NSYM],early_shift;
static unsigned early_slots,early_consumed;
void early_begin(PHY_VARS_gNB *g,NR_gNB_PUSCH *v,const nfapi_nr_pusch_pdu_t *p,int slot){
  const char *mode=getenv("RX_EARLY");
  early_mode=mode?atoi(mode):0;
  if(!early_mode)return;
  AssertFatal(!early_active && !g->scopeData && g->chest_freq==0 && !g->chest_time &&
    p->rb_size==273 && p->bwp_start+p->rb_start==0 && p->dmrs_ports==1 && p->nrOfLayers==1 &&
    p->dmrs_config_type==pusch_dmrs_type1 && p->num_dmrs_cdm_grps_no_data==1 && p->qam_mod_order==8 &&
    p->param_v4.numSpatialStreamIndices==4 && p->nr_of_symbols==12 && p->start_symbol_index==0 &&
    !(p->pdu_bit_map&(PUSCH_PDU_BITMAP_PUSCH_UCI|PUSCH_PDU_BITMAP_PUSCH_PTRS)) &&
    p->transform_precoding==transformPrecoder_disabled && __builtin_popcount(p->ul_dmrs_symb_pos)==1,
    "unsupported pilot-ready grant");
  early_dmrs=__builtin_ctz(p->ul_dmrs_symb_pos);
  AssertFatal(early_dmrs<7,"pilot outside first FFT batch");
  early_gnb=g;early_pv=v;early_grant=p;early_slot=slot;early_active=1;early_slots++;
  memset(antenna_result,0,sizeof(antenna_result));
  const NR_DL_FRAME_PARMS *fp=&g->frame_parms;
  const uint32_t *gold=nr_gold_pusch(fp->N_RB_UL,fp->symbols_per_slot,g->gNB_config.cell_config.phy_cell_id.value,p->scid,slot,early_dmrs);
  int16_t scale=(1/get_beta_dmrs(1,false))*(1<<14);
  nr_pusch_dmrs_rx(fp->Ncp,gold,early_pilot,1000,0,p->rb_size,0,p->dmrs_config_type,scale);
  if(early_mode>=2){
    unsigned offset=0;
    for(int s=0;s<NSYM;s++){
      int n=s<12?(s==early_dmrs?ACTIVE/2:ACTIVE):0;
      v->ul_valid_re_per_slot[s]=n;early_offset[s]=offset;offset+=n*8;
    }
    AssertFatal(offset==301392 && v->ulsch_llrs,"invalid demap storage");
    early_prepare_signs(p,offset);
  }
}
void early_estimate(int a){
  struct early_result *r=antenna_result+a;
  AssertFatal(early_active && !r->ready,"stale early CE");
  puschAntennaProc_t job={.frame_parms=&early_gnb->frame_parms,.symbol=early_dmrs,.pusch_vars=early_pv,.pusch_pdu=early_grant,.delay=&r->delay};
  c16_t *mirror=(c16_t*)early_pv->ul_ch_estimates[a]+early_dmrs*FFT_N;
  memset(mirror,0,FFT_N*sizeof(*mirror));
  estimate_fp16(&job,a,early_pilot,&r->peak,&r->noise,&r->count);
  r->ready=1;
}
int early_amplitude_shift(void){
  int avg=0,peak=0;
  for(int a=0;a<4;a++){AssertFatal(antenna_result[a].ready,"pilot incomplete");avg=max(avg,batch_channel_level[a]);peak=max(peak,antenna_result[a].peak);}
  int shift=(log2_approx(avg)>>1)+1+log2_approx(2);
  return min(14,max(1,shift))+log2_approx(peak>>11);
}
static void consume_early(PHY_VARS_gNB *g,NR_gNB_PUSCH *v,const nfapi_nr_pusch_pdu_t *p,int slot,int sym,int *peak,uint32_t *noise){
  AssertFatal(early_active && g==early_gnb && v==early_pv && sym==early_dmrs && slot==early_slot && p->rnti==early_grant->rnti && p->ul_dmrs_symb_pos==early_grant->ul_dmrs_symb_pos,"mispaired early estimate");
  uint64_t sum=0;int n=0;memset(&v->delay,0,sizeof(v->delay));
  for(int a=0;a<4;a++){
    struct early_result *r=antenna_result+a;
    AssertFatal(r->ready,"antenna missing");
    *peak=max(*peak,r->peak);sum+=r->noise;n+=r->count;
    if(r->delay.valid && r->delay.delay_max_val>v->delay.delay_max_val)v->delay=r->delay;
  }
  AssertFatal(noise && n>0,"noise reduction"); *noise=sum/n;early_active=0;early_consumed++;
}
__attribute__((destructor)) static void early_report(void){fprintf(stderr,"EARLY_CE slots=%u consumed=%u dmrs=%d\n",early_slots,early_consumed,early_dmrs);}

