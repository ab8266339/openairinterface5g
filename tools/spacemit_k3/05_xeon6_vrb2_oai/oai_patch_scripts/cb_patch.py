# SPDX-License-Identifier: LicenseRef-CSSL-1.0

import shutil
def apply(pkg,c):
    p=c/'radio_fp16.h';p.write_text(p.read_text()+'\nvoid early_cb_begin(const int16_t*,uint32_t);\nvoid early_cb_ready(int,int,int);\n')
    p=c/'fp16_fft.c';s=p.read_text().replace('#include "fft_probe.inc"','''static void (*begin_cb)(const int16_t*,uint32_t);
static void (*ready_cb)(int,int,int);
void register_scaler(void (*begin)(const int16_t*,uint32_t), void (*ready)(int,int,int)){begin_cb=begin;ready_cb=ready;}
void early_cb_begin(const int16_t *llr,uint32_t bits){if(begin_cb)begin_cb(llr,bits);}
void early_cb_ready(int a,int lo,int hi){if(ready_cb)ready_cb(a,early_offset[lo],hi<NSYM?early_offset[hi]:301392);}
#include "fft_probe.inc"''');p.write_text(s)
    p=c/'early_ce.inc';s=p.read_text().replace('early_prepare_signs(p,offset);','early_prepare_signs(p,offset);\n    if(getenv("RX_CB_READY"))early_cb_begin(v->ulsch_llrs,p->pusch_data.tb_size*8);')
    # Cache static DMRS references by all variable parameters for this profile.
    a='  const uint32_t *gold='
    s=s.replace(a,'''  static int last_slot=-1,last_sym=-1,last_cell=-1,last_scid=-1,last_cp=-1;
  int cell=g->gNB_config.cell_config.phy_cell_id.value;
  if(!getenv("RX_PILOT_TAB") || slot!=last_slot || early_dmrs!=last_sym || cell!=last_cell || last_scid!=p->scid || last_cp!=fp->Ncp){
  const uint32_t *gold=''')
    s=s.replace('  if(early_mode>=2){','    last_slot=slot;last_sym=early_dmrs;last_cell=cell;last_scid=p->scid;last_cp=fp->Ncp;\n  }\n  if(early_mode>=2){')
    p.write_text(s)
    p=c/'lane_stream.inc';s=p.read_text().replace('ready[4], grid[4],energy[4];','ready[4], grid[4],energy[4],soft[4];')
    marker='      early_bits(id,old->lo,old->hi);'
    s=s.replace(marker,marker+'''
      if(getenv("RX_CB_READY")){
        atomic_store_explicit(&s->soft[id].batches,g,memory_order_release);
        for(int j=0;j<4;j++)while(atomic_load_explicit(&s->soft[j].batches,memory_order_acquire)<(unsigned)g)_mm_pause();
        early_cb_ready(id,old->lo,old->hi);
      }''');p.write_text(s)
    p=c/'nrLDPC_coding_aal.c';s=p.read_text();shutil.copyfile(pkg/'cb_pre.inc',c/'cb_pre.inc')
    a='int32_t nrLDPC_coding_decoder('
    s=s.replace(a,'#include "cb_pre.inc"\n'+a)
    a='    rx_parallel(scale_into_dma,jobs,sizeof(jobs[0]));'
    s=s.replace(a,'''    if(getenv("RX_CB_READY") && bank_live)consume_shadow(tb,data_buffers.inputs,llr_size,llr_decimal);
    else {
      rx_parallel(scale_into_dma,jobs,sizeof(jobs[0]));
      if(getenv("RX_CB_READY"))init_shadow(tb,llr_size,llr_decimal);
    }''')
    s+= '''
__attribute__((destructor)) static void cb_report(void){
  fprintf(stderr,"CB_EARLY consumed=%u verified=%u\\n",adopted,verification_count);
}
'''
    # release while mempools are still alive; introduce forward decl
    s=s.replace('  free_probe_buffers();','  if(getenv("RX_CB_READY"))release_cb_shadow();\n  free_probe_buffers();')
    s=s.replace('int32_t nrLDPC_coding_shutdown()', 'static void release_cb_shadow(void);\nint32_t nrLDPC_coding_shutdown()')
    s+='\nstatic void release_cb_shadow(void){if(bank_live)for(int j=0;j<34;j++)rte_pktmbuf_free(shadow[j]);}\n'
    p.write_text(s)

