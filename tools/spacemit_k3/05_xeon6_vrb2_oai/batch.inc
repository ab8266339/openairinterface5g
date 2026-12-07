/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

enum { MAX_GROUPS=14 };
static void (*issue)(unsigned,unsigned);
static void (*await_done)(uint32_t);
static uint32_t (*sample_done)(void);
void rx_fft_pipeline_register(void (*enqueue)(unsigned,unsigned),void (*wait)(uint32_t),uint32_t (*poll)(void)){
  issue=enqueue;await_done=wait;sample_done=poll;
}
struct batch_event { unsigned lo,hi,before,after,nextmask; uint64_t enq,enqueued,observed,begin,end; };
static struct batch_event events[200][MAX_GROUPS];
static unsigned group_counts[200];
static int pipeline_width, pipeline_mode, detailed;
static void set_range(struct fft_probe_job *jobs,int lo,int hi){
  for(int i=0;i<4;i++){jobs[i].lo=lo;jobs[i].hi=hi;}
}
static void pack_more_and_combine(void *arg){
  struct fft_probe_job *j=arg;
  combine_dispatch(arg);
  if(j->extra_lo<j->extra_hi){
    struct fft_probe_job next=*j;
    next.lo=j->extra_lo;next.hi=j->extra_hi;pack_fft(&next);
  }
}
static uint32_t mask_for(int lo,int hi){return ((1u<<(2*hi))-1)^((1u<<(2*lo))-1);}
static void enqueue_group(struct batch_event *e){
  e->enq=ns_now(); issue(2*e->lo,2*e->hi);e->enqueued=ns_now();
}
static void pipeline_slot(struct fft_probe_job *jobs){
  const int width=pipeline_width, n=(NSYM+width-1)/width;
  struct batch_event *e=events[fft_trials];group_counts[fft_trials]=n;
  for(int g=0;g<n;g++){e[g].lo=g*width;e[g].hi=(g+1)*width<NSYM?(g+1)*width:NSYM;}
  uint64_t start=ns_now(),packed=0,wait=0,combine=0,t;
  if(pipeline_mode==1 || pipeline_mode==3){
    set_range(jobs,0,NSYM);rx_parallel(pack_fft,jobs,sizeof(*jobs));
    packed+=ns_now()-start;
    for(int g=0;g<(pipeline_mode==3?n:2);g++)enqueue_group(&e[g]);
  }else{
    for(int g=0;g<2;g++){
      set_range(jobs,e[g].lo,e[g].hi);t=ns_now();rx_parallel(pack_fft,jobs,sizeof(*jobs));packed+=ns_now()-t;enqueue_group(&e[g]);
    }
  }
  for(int g=0;g<n;g++){
    t=ns_now();await_done(mask_for(e[g].lo,e[g].hi));e[g].observed=ns_now();wait+=e[g].observed-t;
    set_range(jobs,e[g].lo,e[g].hi);
    int two=g+2;
    for(int i=0;i<4;i++){jobs[i].extra_lo=(two<n)?e[two].lo:0;jobs[i].extra_hi=(two<n)?e[two].hi:0;}
    e[g].nextmask=g+1<n?mask_for(e[g+1].lo,e[g+1].hi):0;
    if(detailed)e[g].before=sample_done();
    e[g].begin=ns_now();
    rx_parallel(pipeline_mode==2?pack_more_and_combine:combine_dispatch,jobs,sizeof(*jobs));
    e[g].end=ns_now();combine+=e[g].end-e[g].begin;
    if(detailed)e[g].after=sample_done();
    if(two<n && pipeline_mode!=3)enqueue_group(&e[two]);
  }
  fft_times[fft_trials]=(struct probe_latency){packed,wait,combine};
  fft_trials++;
}
static void flush_events(void){
  if(!pipeline_mode || !fft_trials)return;
  FILE *f=fopen("batches.csv","w");if(!f)abort();
  fprintf(f,"request,group,lo,hi,enq,enqueued,observed,combine_begin,combine_end,next_mask,done_before,done_after\n");
  for(int i=0;i<fft_trials;i++)for(unsigned g=0;g<group_counts[i];g++){
    struct batch_event *v=&events[i][g];
    fprintf(f,"%d,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%u,%u,%u\n",i,g,v->lo,v->hi,(unsigned long long)v->enq,(unsigned long long)v->enqueued,(unsigned long long)v->observed,(unsigned long long)v->begin,(unsigned long long)v->end,v->nextmask,v->before,v->after);
  }
  fclose(f);
}

