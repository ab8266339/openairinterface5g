/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* A shadow bank of mbufs owned solely by the single-request replay.
   Input lengths come from a real TB and must match the current decoder contract
   again before ownership transfers. No payload is retained across requests. */
static struct rte_mbuf *shadow[34];
static unsigned cb_start[35];
static int shadow_bits,shadow_frac;
static uint32_t shadow_A;
static const int16_t *active_llr;
static unsigned bank_live,adopted,verification_count;
static struct cb_lane_state { _Alignas(64) uint64_t written; } cb_lane[4];
extern void register_scaler(void (*)(const int16_t*,uint32_t),void (*)(int,int,int));
static void start_shadow(const int16_t *llr,uint32_t tb_bits){
  AssertFatal(!active_llr && llr && tb_bits==shadow_A,"stale CB scratch or changed TB size");
  active_llr=llr;
  for(int i=0;i<4;i++)cb_lane[i].written=0;
}
static void scale_ready(int lane,int previous,int ready){
  if(!active_llr)return;
  for(int j=lane;j<34;j+=4){
    unsigned end=cb_start[j+1];
    if(end<=(unsigned)previous || end>(unsigned)ready)continue;
    AssertFatal(!(cb_lane[lane].written&(1ull<<j)),"duplicate CB");
    r261_llr_scaling(active_llr+cb_start[j],end-cb_start[j],rte_pktmbuf_mtod(shadow[j],uint8_t*),shadow_bits,shadow_frac);
    cb_lane[lane].written|=1ull<<j;
  }
}
static void init_shadow(nrLDPC_TB_decoding_parameters_t *tb,int bits,int frac){
  AssertFatal(!bank_live && tb->C==34 && tb->Qm==8 && tb->BG==1 && tb->Z==384 && tb->max_ldpc_iterations==8 && tb->nb_layers==1,"unsupported CB layout");
  for(int j=0;j<34;j++){
    unsigned n=j<tb->first_rE2?tb->E:tb->E2;
    shadow[j]=rte_pktmbuf_alloc(active_dev.in_mbuf_pool);
    AssertFatal(shadow[j] && !(n%8) && rte_pktmbuf_append(shadow[j],n) && rte_pktmbuf_tailroom(shadow[j])>=8,"CB input allocation");
    cb_start[j+1]=cb_start[j]+n;
  }
  AssertFatal(cb_start[34]==301392,"inconsistent coded-bit count");
  shadow_A=tb->A;shadow_bits=bits;shadow_frac=frac;bank_live=1;
  register_scaler(start_shadow,scale_ready);
}
static void consume_shadow(nrLDPC_TB_decoding_parameters_t *tb,struct rte_bbdev_op_data *inputs,int bits,int frac){
  uint64_t got=0; for(int a=0;a<4;a++)got|=cb_lane[a].written;
  AssertFatal(got==((1ull<<34)-1) && active_llr==tb->llr && tb->A==shadow_A && bits==shadow_bits && frac==shadow_frac && tb->BG==1 && tb->Z==384 && tb->Qm==8 && tb->nb_layers==1 && tb->max_ldpc_iterations==8,"CB input pairing");
  for(int j=0;j<34;j++){
    unsigned n=j<tb->first_rE2?tb->E:tb->E2;
    AssertFatal(cb_start[j+1]-cb_start[j]==n && rte_pktmbuf_data_len(shadow[j])==n && inputs[j].length==n,"CB E mismatch");
    if(getenv("RX_AUDIT_BITS")){
      uint8_t reference[LDPC_MAX_CB_SIZE+8];
      r261_llr_scaling(tb->llr+cb_start[j],n,reference,bits,frac);
      AssertFatal(!memcmp(reference,rte_pktmbuf_mtod(shadow[j],uint8_t*),n),"quantized CB mismatch");
      verification_count++;
    }
    struct rte_mbuf *old=inputs[j].data; inputs[j].data=shadow[j]; shadow[j]=old;
  }
  active_llr=NULL;adopted++;
}

