# SPDX-License-Identifier: LicenseRef-CSSL-1.0

"""Add bounded, single-slot parallelism to the private 4Rx benchmark."""
from pathlib import Path
import shutil

def apply(pkg,c):
    def edit(text,old,new):
        if text.count(old)!=1: raise ValueError(old)
        return text.replace(old,new,1)
    shutil.copyfile(pkg/'rx_team.inc',c/'rx_team.inc')
    hdr=c/'radio_fp16.h'
    hdr.write_text(hdr.read_text()+'''
static inline int rx_four(void){return getenv("R261_FOUR")!=NULL;}
void rx_parallel(void (*fn)(void *),void *args,size_t stride);
''')
    p=c/'fp16_fft.c'; s=p.read_text()
    pos=s.index('void fp16_front(')
    s=s[:pos]+'''#include "rx_team.inc"
struct antenna_job {
  const c16_t *in;
  c16_t *out;
  int antenna;
  const int *begins;
  const bool *used;
  const rx_half (*phases)[PAD];
};
static void antenna_fft(void *arg){
  const struct antenna_job *job=arg;
  _Alignas(64) rx_half buf[FFT_N];
  for(int s=0;s<NSYM;s++) if(job->used[s]){
    transform(job->in+job->begins[s],buf);
    for(int k=0;k<ACTIVE;k+=16){
      __m512i index=_mm512_loadu_si512(reverse_index+k);
      __m512h v=(__m512h)_mm512_i32gather_epi32(index,buf,4);
      v=_mm512_fmul_pch(v,load_half(job->phases[s]+k));
      store_half(rx_grid[job->antenna][s]+k,v);
      _mm512_storeu_si512(job->out+s*FFT_N+k,to_fixed(_mm512_mul_ph(v,_mm512_set1_ph(128))));
    }
  }
}
'''+s[pos:]
    i=s.index('  _Alignas(64) rx_half buf',s.index('void fp16_front('))
    s=s[:i]+s[i:].replace('  _Alignas(64) rx_half buf[FFT_N];','  int begins[NSYM]={0};\n  _Alignas(64) rx_half phases[NSYM][PAD];',1)
    s=s.replace('    _Alignas(64) rx_half phases[PAD];','    begins[s]=begin;')
    s=s.replace('store_half(phases+k,','store_half(phases[s]+k,')
    i=s.index('    for(int a=0;a<NANT;a++){',s.index('void fp16_front('))
    s=s[:i]+'''  }
  struct antenna_job jobs[NANT];
  for(int a=0;a<NANT;a++) jobs[a]=(struct antenna_job){in[a],out[a]+offset,a,begins,used,phases};
  if(rx_four()) rx_parallel(antenna_fft,jobs,sizeof(jobs[0]));
  else for(int a=0;a<NANT;a++) antenna_fft(&jobs[a]);
  for(int s=0;s<NSYM;s++) if(used[s]) rx_fft_count+=NANT;
}
'''
    p.write_text(s)
    p=c/'nr_ul_channel_estimation.c';s=p.read_text()
    s=edit(s,'int numAntennas = gNB->dmrs_num_antennas_per_thread;', 'int numAntennas = rx_four()?1:gNB->dmrs_num_antennas_per_thread;')
    s=edit(s,'    if (job_id == num_jobs - 1)', '    if (rx_four()) continue;\n    if (job_id == num_jobs - 1)')
    s=edit(s,'  } // Antenna Loop','  } // Antenna Loop\n  if(rx_four()){ AssertFatal(num_jobs==4,"antenna job count"); rx_parallel(nr_pusch_antenna_processing,rdatas,sizeof(rdatas[0])); }')
    p.write_text(s)
    p=c/'nr_ulsch_demodulation.c';s=p.read_text()
    s=edit(s,'int numSymbols = gNB->num_pusch_symbols_per_thread;', 'int numSymbols = rx_four()?3:gNB->num_pusch_symbols_per_thread;')
    s=edit(s,'      pushTpool(&gNB->threadPool, t);','      if(!rx_four()) pushTpool(&gNB->threadPool, t);')
    s=edit(s,'  } // symbol loop','  } // symbol loop\n  if(rx_four()){AssertFatal(sz_arr==4,"symbol job count"); rx_parallel(nr_pusch_symbol_processing,arr,sizeof(arr[0]));}')
    s=edit(s,'  int size_est = ceil_mod(nb_re_pusch * frame_parms->symbols_per_slot, 16);','  int levsym=getenv("R261_DIRECT")?0:meas_symbol;\n  int size_est = getenv("R261_DIRECT")?nb_re_pusch:ceil_mod(nb_re_pusch * frame_parms->symbols_per_slot,16);')
    s=edit(s,'[meas_symbol * nb_re_pusch]', '[levsym * nb_re_pusch]')
    s=edit(s,'nr_channel_level(meas_symbol, size_est','nr_channel_level(levsym, size_est')
    s=edit(s,'    nr_codeword_unscrambling_init(scrambling_sequences_arr[u], G[u], 0, p->data_scrambling_id, p->rnti);','''    if(getenv("R261_DIRECT")){
      // Gold reference depends on length, codeword, scrambling ID and RNTI only.
      static _Alignas(64) int16_t signs[301392+96];
      static int length=-1, nid=-1, rnti=-1;
      AssertFatal(group_size==1 && G[u]==301392,"unknown scrambling layout");
      if(length!=G[u] || nid!=p->data_scrambling_id || rnti!=p->rnti){
        nr_codeword_unscrambling_init(signs,G[u],0,p->data_scrambling_id,p->rnti);
        length=G[u]; nid=p->data_scrambling_id; rnti=p->rnti;
      }
      scrambling_sequences_arr[u]=signs;
    } else nr_codeword_unscrambling_init(scrambling_sequences_arr[u],G[u],0,p->data_scrambling_id,p->rnti);''')
    p.write_text(s)
    p=c/'nrLDPC_coding_aal.c';s=p.read_text()
    s=edit(s,'          memcpy(data, &input[j * LDPC_MAX_CB_SIZE], data_len);','          AssertFatal(input!=NULL,"direct mode requires normal mbuf");\n          memcpy(data, &input[j * LDPC_MAX_CB_SIZE], data_len);')
    s=edit(s,'          rte_memcpy(data, &input[j * LDPC_MAX_CB_SIZE], data_len);','          if(input) rte_memcpy(data,&input[j*LDPC_MAX_CB_SIZE],data_len);')
    i=s.index('int32_t nrLDPC_coding_decoder(')
    s=s[:i]+'''extern void rx_parallel(void (*fn)(void *),void *args,size_t stride);
struct scale_cb {int16_t *src; uint8_t *dst; unsigned n;};
struct scale_range {struct scale_cb *cb; int first,end,bits,frac;};
static void scale_into_dma(void *arg){
  struct scale_range *r=arg;
  for(int j=r->first;j<r->end;j++) r261_llr_scaling(r->cb[j].src,r->cb[j].n,r->cb[j].dst,r->bits,r->frac);
}
'''+s[i:]
    i=s.index('int32_t nrLDPC_coding_decoder('); end=s.index('int32_t nrLDPC_coding_encoder',i); part=s[i:end]
    part=edit(part,'  int offset = 0;', '  int direct=getenv("R261_DIRECT")!=NULL;\n  int offset = 0;')
    part=edit(part,'  for (int h = 0; h < nrLDPC_slot_decoding_parameters->nb_TBs; ++h) {','  if(!direct) for (int h = 0; h < nrLDPC_slot_decoding_parameters->nb_TBs; ++h) {')
    part=edit(part,'                                l_ol,','                                direct?NULL:l_ol,')
    part=edit(part,'  ret = start_pmd_dec(','''  if(direct){
    AssertFatal(nrLDPC_slot_decoding_parameters->nb_TBs==1 && num_segments==34 && !active_dev.is_t2,"direct scaling geometry");
    nrLDPC_TB_decoding_parameters_t *tb=&nrLDPC_slot_decoding_parameters->TBs[0];
    struct scale_cb cb[34]; struct scale_range jobs[4];
    size_t pos=0;
    for(int j=0;j<34;j++){
      struct rte_mbuf *m=data_buffers.inputs[j].data;
      unsigned n=j<tb->first_rE2?tb->E:tb->E2;
      AssertFatal(n==data_buffers.inputs[j].length && !(n%8) && rte_pktmbuf_tailroom(m)>=8,"LLR buffer bounds");
      cb[j]=(struct scale_cb){tb->llr+pos,rte_pktmbuf_mtod(m,uint8_t*),n};
      pos+=n;
    }
    for(int j=0;j<4;j++) jobs[j]=(struct scale_range){cb,j*34/4,(j+1)*34/4,llr_size,llr_decimal};
    rx_parallel(scale_into_dma,jobs,sizeof(jobs[0]));
  }
  ret = start_pmd_dec(''')
    p.write_text(s[:i]+part+s[end:])

