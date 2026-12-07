# SPDX-License-Identifier: LicenseRef-CSSL-1.0

def apply(c):
    # Carry the same OAI threshold test across an FP16 transform. No truncation
    # in the search window: inspect the full 4096-bin impulse response.
    p=c/'fp16_fft.c';s=p.read_text()
    i=s.index('void fp16_front(');s=s[:i]+'''static unsigned bit_reverse12(unsigned x){
  x=((x&0x555u)<<1)|((x>>1)&0x555u);
  x=((x&0x333u)<<2)|((x>>2)&0x333u);
  return ((x&15u)<<8)|(x&0xf0u)|((x>>8)&15u);
}
void fp16_delay(const c16_t *ls,delay_t *delay){
  _Alignas(64) rx_half bins[FFT_N];
  transform(ls,bins);
  uint64_t total=0;
  int best=0,position=0;
  for(int j=0;j<FFT_N;j+=16){
    __m512i v=to_fixed(_mm512_mul_ph(load_half(bins+j),_mm512_set1_ph(128)));
    __m512i powers=_mm512_srli_epi32(_mm512_madd_epi16(v,v),1);
    total+=_mm512_reduce_add_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(powers)));
    total+=_mm512_reduce_add_epi64(_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(powers,1)));
    int peak=_mm512_reduce_max_epi32(powers);
    if(peak>=best){
      unsigned mask=_mm512_cmpeq_epi32_mask(powers,_mm512_set1_epi32(peak));
      while(mask){
        int t=(-bit_reverse12(j+__builtin_ctz(mask)))&(FFT_N-1);
        if(peak>best || t<position){best=peak;position=t;}
        mask &=mask-1;
      }
    }
  }
  if(position>FFT_N/2)position-=FFT_N;
  delay->delay_max_pos=position;delay->delay_max_val=best;
  delay->valid=total/FFT_N && (best/(total/FFT_N)>15);
  delay->est_delay=delay->valid?position:0;
}
'''+s[i:];p.write_text(s)
    p=c/'radio_fp16.h';p.write_text(p.read_text()+'\nvoid fp16_delay(const c16_t *ls,delay_t *delay);\n')
    p=c/'fp16_chest.inc';s=p.read_text().replace('nr_est_delay(FFT_N,delay_input,impulse,job->delay);','if(getenv("R261_DELAY")) fp16_delay(delay_input,job->delay);\n  else nr_est_delay(FFT_N,delay_input,impulse,job->delay);');p.write_text(s)
    p=c/'ulsim.c';s=p.read_text()
    a='        uint64_t r261_end = r261_svc_now();'
    assert s.count(a)==1
    s=s.replace(a,a+'\n        if(r261_service_count<65536) r261_delays[r261_service_count]=pusch_vars->delay.est_delay;')
    s=s.replace('static void r261_iq_exchange','static int r261_delays[65536];\nstatic void r261_iq_exchange')
    a='  fprintf(stderr,"FP16_DISPATCH'
    s=s.replace(a,'''  FILE *timing_adv=fopen("delay.txt","w"); if(!timing_adv) abort();
  for(unsigned i=0;i<r261_service_count;i++)fprintf(timing_adv,"%d\\n",r261_delays[i]);
  fclose(timing_adv);
'''+a)
    p.write_text(s)
    p=c/'nrLDPC_coding_aal.c';s=p.read_text()
    s=s.replace('static unsigned reused_slots','static uint64_t harq_hash=14695981039346656037ull;\nstatic unsigned reused_slots')
    a='      active_dev.harq_buffers[pruned_segment_offset].length = harq_output->length;'
    assert s.count(a)==1
    s=s.replace(a,a+'''
      if(getenv("R261_VERIFY_HARQ")){
        const unsigned char *b=rte_pktmbuf_mtod_offset(active_dev.harq_buffers[pruned_segment_offset].data,unsigned char*,harq_output->offset);
        AssertFatal(!active_dev.support_internal_harq_memory && (uint64_t)harq_output->offset+harq_output->length<=active_dev.harq_buffers[pruned_segment_offset].data->buf_len-active_dev.harq_buffers[pruned_segment_offset].data->data_off,"HARQ extent");
        harq_hash^=harq_output->length; harq_hash*=1099511628211ull;
        for(unsigned k=0;k<harq_output->length;k++){harq_hash^=b[k]; harq_hash*=1099511628211ull;}
      }''')
    s=s.replace('  r261_flush();','  r261_flush();\n  if(getenv("R261_VERIFY_HARQ"))fprintf(stderr,"HARQ_HASH %016llx\\n",(unsigned long long)harq_hash);')
    p.write_text(s)

