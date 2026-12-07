/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

struct slot_stream;
struct lane_stream_job {struct slot_stream *slot;struct fft_probe_job job;int lane;};
struct ready_line {_Alignas(64) _Atomic unsigned batches;};
struct slot_stream {
  struct ready_line ready[4];
  _Alignas(64) _Atomic unsigned released;
  int n;struct batch_event *e;
  uint64_t pack,wait,combine;
};
static void stream_lane(void *arg){
  struct lane_stream_job *l=arg;struct slot_stream *s=l->slot;
  int id=l->lane;
  for(int g=0;g<=s->n;g++){
    if(g<s->n){
      struct batch_event *new=s->e+g;
      l->job.lo=new->lo;l->job.hi=new->hi;
      uint64_t t=id==0?ns_now():0;
      pack_fft(&l->job);
      atomic_store_explicit(&s->ready[id].batches,g+1,memory_order_release);
      if(id==0){
        for(int i=1;i<4;i++)while(atomic_load_explicit(&s->ready[i].batches,memory_order_acquire)<(unsigned)(g+1))_mm_pause();
        s->pack+=ns_now()-t;enqueue_group(new);
      }
    }
    if(g==0) continue;
    struct batch_event *old=s->e+g-1;
    if(!id){
      uint64_t t=ns_now();await_done(mask_for(old->lo,old->hi));old->observed=ns_now();s->wait+=old->observed-t;
      old->nextmask=g<s->n?mask_for(s->e[g].lo,s->e[g].hi):0;
      if(detailed)old->before=sample_done();
      old->begin=ns_now();atomic_store_explicit(&s->released,g,memory_order_release);
    }else while(atomic_load_explicit(&s->released,memory_order_acquire)<(unsigned)g)_mm_pause();
    l->job.lo=old->lo;l->job.hi=old->hi;
    combine_dispatch(&l->job);
    if(!id){
      old->end=ns_now();s->combine+=old->end-old->begin;
      if(detailed)old->after=sample_done();
    }
  }
}
static void stream_slot(struct fft_probe_job *jobs,struct batch_event *events_now,int n){
  struct slot_stream ctx={.n=n,.e=events_now};
  struct lane_stream_job workers[4];
  for(int i=0;i<4;i++)workers[i]=(struct lane_stream_job){&ctx,jobs[i],i};
  rx_parallel(stream_lane,workers,sizeof(workers[0]));
  fft_times[fft_trials]=(struct probe_latency){ctx.pack,ctx.wait,ctx.combine};
  fft_trials++;
}

