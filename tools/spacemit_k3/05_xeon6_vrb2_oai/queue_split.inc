/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* One owner (CPU 0). A bit identifies a permanently assigned descriptor. */
static unsigned next_op;
static uint32_t returned_ops;
static const uint32_t all_ops=(1u<<HWOPS)-1;
static uint32_t completion_poll(void){
  struct rte_bbdev_fft_op *ops[HWOPS];
  unsigned n=rte_bbdev_dequeue_fft_ops(active_dev.dev_id,probe_q,ops,HWOPS);
  for(unsigned i=0;i<n;i++){
    unsigned id=(uintptr_t)ops[i]->opaque_data;
    AssertFatal(id<next_op && probe_ops[id]==ops[i] && !(returned_ops&(1u<<id)) && ops[i]->status==0,"unexpected FFT completion");
    returned_ops|=1u<<id;
  }
  return returned_ops;
}
static void submit_range(unsigned first,unsigned end){
  if(first==0){
    AssertFatal(!next_op || (next_op==HWOPS && returned_ops==all_ops),"previous slot not drained");
    next_op=0; returned_ops=0;
    for(unsigned i=0;i<HWOPS;i++){probe_ops[i]->status=0;probe_ops[i]->opaque_data=(void *)(uintptr_t)i;}
  }
  AssertFatal(first==next_op && first<end && end<=HWOPS,"FFT submit bounds");
  uint64_t deadline=rte_get_timer_cycles()+rte_get_timer_hz()/2;
  while(next_op<end){
    unsigned n=rte_bbdev_enqueue_fft_ops(active_dev.dev_id,probe_q,probe_ops+next_op,end-next_op);
    next_op+=n;
    if(!n){completion_poll();rte_pause();}
    AssertFatal(rte_get_timer_cycles()<deadline,"FFT enqueue timeout");
  }
}
static void await_range(uint32_t mask){
  uint64_t deadline=rte_get_timer_cycles()+rte_get_timer_hz()/2;
  while((returned_ops&mask)!=mask){
    completion_poll();
    AssertFatal(rte_get_timer_cycles()<deadline,"FFT dequeue timeout");
    rte_pause();
  }
}
extern void rx_fft_pipeline_register(void(*)(unsigned,unsigned),void(*)(uint32_t),uint32_t(*)(void));

