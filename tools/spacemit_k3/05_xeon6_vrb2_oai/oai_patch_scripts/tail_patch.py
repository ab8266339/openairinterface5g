# SPDX-License-Identifier: LicenseRef-CSSL-1.0

import shutil
def apply(pkg,c):
    def one(s,old,new):
        if s.count(old)!=1:raise ValueError(old)
        return s.replace(old,new)
    for n in ('tail_scale.inc','slot_counters.inc'):shutil.copyfile(pkg/n,c/n)
    p=c/'ulsim.c';s='#ifndef _GNU_SOURCE\n#define _GNU_SOURCE\n#endif\n'+p.read_text()
    a='static void r261_iq_exchange'
    s=one(s,a,'#include "slot_counters.inc"\n'+a)
    a='        uint64_t r261_start = r261_svc_now();'
    s=one(s,a,'''        int memory_diag=getenv("RX_MEMORY_DIAG")!=NULL;
        if(getenv("RX_COLD_WAVE"))for(int a=0;a<4;a++)cold_wave(rxdata[a]+slot_offset,(size_t)slot_length*sizeof(c16_t));
        if(memory_diag){
          AssertFatal(mem_slots_n<200,"memory trace overflow");
          if(!mem_slots_n)mem_init();
          mem_snapshot(&mem_slots[mem_slots_n].a);
        }
'''+a)
    a='        uint64_t r261_end = r261_svc_now();'
    s=one(s,a,a+'\n        if(memory_diag){mem_snapshot(&mem_slots[mem_slots_n].b);mem_slots_n++;}')
    p.write_text(s)
    p=c/'nrLDPC_coding_aal.c';s=p.read_text()
    a='static void scale_into_dma(void *arg){'
    s=one(s,a,'''#include "tail_scale.inc"
static int coarse_aal,blocked_scale,check_scaled;
static unsigned scale_verified;
'''+a)
    a='  for(int j=r->first;j<r->end;j++) r261_llr_scaling(r->cb[j].src,r->cb[j].n,r->cb[j].dst,r->bits,r->frac);'
    s=one(s,a,'''  for(int j=r->first;j<r->end;j++){
    struct scale_cb *item=&r->cb[j];
    if(!blocked_scale){r261_llr_scaling(item->src,item->n,item->dst,r->bits,r->frac);continue;}
    scale_blocked(item->src,item->n,item->dst,r->bits,r->frac);
    if(check_scaled){
      uint8_t reference[LDPC_MAX_CB_SIZE+8];
      r261_llr_scaling(item->src,item->n,reference,r->bits,r->frac);
      AssertFatal(!memcmp(item->dst,reference,item->n+8),"AAL bytes mismatch");
      __atomic_add_fetch(&scale_verified,1,__ATOMIC_RELAXED);
    }
  }''')
    s=one(s,'static int coarse_aal,blocked_scale,check_scaled;', 'static int blocked_scale,check_scaled;')
    s=one(s,'static r261_row *r261_cur;', 'static r261_row *r261_cur;\nstatic int coarse_aal;')
    s=s.replace('r261_cur ? r261_now() : 0','r261_cur && !coarse_aal ? r261_now() : 0').replace('if (r261_cur) { r261_cur->enq_ns','if (r261_cur && !coarse_aal) { r261_cur->enq_ns').replace('if (r261_cur) { r261_cur->deq_ns','if (r261_cur && !coarse_aal) { r261_cur->deq_ns')
    a='  const int r261_on = getenv("R261_AAL_TRACE") != NULL;'
    s=one(s,a,a+'\n  coarse_aal=getenv("RX_COARSE")!=NULL;blocked_scale=getenv("RX_BLOCK_SCALE")!=NULL;check_scaled=getenv("RX_AUDIT_BITS")!=NULL;')
    s+='\n__attribute__((destructor)) static void report_scaling(void){fprintf(stderr,"TAIL_SCALE checked=%u\\n",scale_verified);}\n'
    p.write_text(s)
    p=c/'fast_io.inc';s=p.read_text()
    i=s.index('static void combine_streams(');j=s.index('static void pack_contiguous(',i)
    front=s[i:j].replace('combine_streams','combine_prefetched',1)
    a='    for(int j=0;j<1024;j+=16){'
    front=one(front,a,a+'''
      // All FFT descriptors for this group were returned before this call.
      int ahead=(FFT_N-ACTIVE/2+j+96)&1023;
      for(int r=0;r<4;r++)_mm_prefetch((const char*)(input[r]+ahead),_MM_HINT_T0);''')
    front=front.replace('split_input(input[','split_direct(input[')
    s=s[:j]+'''static inline __m512h split_direct(const c16_t *p,int off){
  if(off<=1008)return c16_scaled(p+off,1.f/256);
  AssertFatal(off==1018,"occupied FFT wrap");
  __m512i x=_mm512_alignr_epi32(_mm512_loadu_si512(p),_mm512_loadu_si512(p+1008),10);
  return _mm512_mul_ph(_mm512_cvtepi16_ph(x),_mm512_set1_ph(1.f/256));
}
'''+front+s[j:]
    p.write_text(s)
    p=c/'fft_probe.inc';s=p.read_text().replace('if(getenv("RX_FAST_IO"))combine_streams(arg);','if(getenv("RX_PREFETCH"))combine_prefetched(arg);else if(getenv("RX_FAST_IO"))combine_streams(arg);')
    assert 'combine_prefetched(arg)' in s;p.write_text(s)


    from extra_patch import apply as apply_extra
    apply_extra(c)
