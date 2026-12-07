# SPDX-License-Identifier: LicenseRef-CSSL-1.0

from pathlib import Path
import shutil
def apply(pkg,c):
    def sub(s,a,b):
        if s.count(a)!=1: raise ValueError(a)
        return s.replace(a,b)
    for name in ('early_ce.inc','early_dem.inc'):shutil.copyfile(pkg/name,c/name)
    p=c/'radio_fp16.h';p.write_text(p.read_text()+'''
extern int early_mode,early_dmrs,early_offset[NSYM], early_shift;
extern NR_gNB_PUSCH *early_pv;
extern const nfapi_nr_pusch_pdu_t *early_grant;
void early_begin(PHY_VARS_gNB*,NR_gNB_PUSCH*,const nfapi_nr_pusch_pdu_t*,int);
void early_estimate(int);
void early_prepare_energy(int);
void early_prepare_signs(const nfapi_nr_pusch_pdu_t*,int);
int early_amplitude_shift(void);
void early_bits(int,int,int);
''')
    p=c/'ulsim.c';s=p.read_text()
    s=sub(s,'        uint64_t r261_start = r261_svc_now();','        uint64_t r261_start = r261_svc_now();\n        early_begin(gNB,pusch_vars,pusch_pdu,slot);')
    # Diagnostic hash of actual LLRs after service timing.
    a='        uint64_t r261_end = r261_svc_now();'
    s=sub(s,a,a+'''
        if(getenv("RX_AUDIT_BITS")){
          const unsigned char *bytes=(const unsigned char*)pusch_vars->ulsch_llrs;
          uint64_t h=14695981039346656037ull;
          for(size_t k=0;k<available_bits*sizeof(int16_t);k++){h^=bytes[k];h*=1099511628211ull;}
          printf("LLR_DIGEST %d %016llx\\n",trial,(unsigned long long)h);
        }''')
    p.write_text(s)
    p=c/'nr_ul_channel_estimation.c';s=p.read_text()
    s=sub(s,'#include "fp16_chest.inc"','#include "fp16_chest.inc"\n#include "early_ce.inc"')
    a='  c16_t pilot[3280] __attribute__((aligned(32)));'
    s=sub(s,a,'''  if(early_mode){
    AssertFatal(nl==0 && p==0 && lp==0 && ant_port_start==0 && bwp_start_subcarrier==0,"early CE geometry");
    consume_early(gNB,pusch_vars,pusch_pdu,Ns,symbol,max_ch,nvar);
    return 0;
  }
'''+a);p.write_text(s)
    p=c/'fast_io.inc';s=p.read_text()
    a='\n  }\n}\nstatic void pack_contiguous'
    s=sub(s,a,'\n    if(early_mode && s==early_dmrs) early_estimate(a);'+a);p.write_text(s)
    p=c/'fp16_symbols.inc';s=p.read_text()
    s=sub(s,'static void cache_energy(int symbol){\n  for(int k=0;k<ACTIVE;k+=16){','static void energy_range(int symbol,int lo,int hi){\n  for(int k=lo;k<hi;k+=16){')
    a='static void demap_fp16(NR_gNB_PUSCH *pv,const nfapi_nr_pusch_pdu_t *p,int symbol,int shift,int16_t *llr,const int16_t *seq){'
    s=sub(s,a,'static void cache_energy(int symbol){ energy_range(symbol,0,ACTIVE); }\n'+a.replace('demap_fp16','demap_range').replace('*seq){','*seq,int first,int end){'))
    s=sub(s,'for(int j=0;j<ns;j+=16)','for(int j=first;j<end;j+=16)')
    s=sub(s,'  __atomic_add_fetch(&rx_sym_count','  if(first==0)__atomic_add_fetch(&rx_sym_count')
    s+='\n'+a+'\n  demap_range(pv,p,symbol,shift,llr,seq,0,pv->ul_valid_re_per_slot[symbol]);\n}\n'
    p.write_text(s)
    p=c/'nr_ulsch_demodulation.c';s=p.read_text()
    s=sub(s,'#include "fp16_symbols.inc"','#include "fp16_symbols.inc"\n#include "early_dem.inc"')
    s=sub(s,'if (full_rx()) cache_energy','if (full_rx() && early_mode<2) cache_energy')
    a=s.index('      // Gold reference depends');b=s.index('    } else nr_codeword_unscrambling_init',a)
    s=s[:a]+'''      early_prepare_signs(p,G[u]);
      scrambling_sequences_arr[u]=early_signs;
'''+s[b:]
    a='if(rx_four()){AssertFatal(sz_arr==4,"symbol job count"); rx_parallel(nr_pusch_symbol_processing,arr,sizeof(arr[0]));}'
    s=sub(s,a,'''if(early_mode>=2){
      AssertFatal(group_size==1 && early_pv==joint_pv && joint_pv->log2_maxh+log2_approx(max_ch>>11)==early_amplitude_shift(),"early soft-bit scale");
      for(int s=0;s<12;s++)AssertFatal(map_uci[0].ulsch_offset[s]==early_offset[s] && joint_pv->llr_offset[s]==early_offset[s],"early soft-bit offset");
      for(int t=0;t<sz_arr;t++) completed_task_ans(&ans);
    } else '''+a);p.write_text(s)
    p=c/'lane_stream.inc';s=p.read_text().replace('struct ready_line ready[4];','struct ready_line ready[4], grid[4],energy[4];')
    a='    combine_dispatch(&l->job);'
    s=sub(s,a,a+'''
    if(early_mode>=2){
      atomic_store_explicit(&s->grid[id].batches,g,memory_order_release);
      for(int j=0;j<4;j++)while(atomic_load_explicit(&s->grid[j].batches,memory_order_acquire)<(unsigned)g)_mm_pause();
      if(g==1){
        early_prepare_energy(id);
        atomic_store_explicit(&s->energy[id].batches,1,memory_order_release);
        for(int j=0;j<4;j++)while(!atomic_load_explicit(&s->energy[j].batches,memory_order_acquire))_mm_pause();
      }
      early_bits(id,old->lo,old->hi);
    }''')
    p.write_text(s)

