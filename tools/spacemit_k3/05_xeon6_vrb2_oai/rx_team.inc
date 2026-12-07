/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Single request at a time. The caller owns CPU0 and participates in every launch. */
#include <stdatomic.h>
#include <sched.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <errno.h>
static struct lane {
  _Alignas(64) _Atomic int seq,complete;
  pthread_t tid;
  int id;
  unsigned calls;
} lanes[4];
static void (*task_fn)(void *);
static void *task_args[4];
static int stop_team, launched, dedicated;
static pthread_once_t team_once=PTHREAD_ONCE_INIT;
static void await_change(_Atomic int *address,int old){
  if(dedicated){
    while(atomic_load_explicit(address,memory_order_acquire)==old) _mm_pause();
    return;
  }
  for(int i=0;i<200;i++){
    if(atomic_load_explicit(address,memory_order_acquire)!=old) return;
    _mm_pause();
  }
  while(atomic_load_explicit(address,memory_order_acquire)==old)
    syscall(SYS_futex,address,FUTEX_WAIT_PRIVATE,old,NULL,NULL,0);
}
static void post(_Atomic int *address,int value){
  atomic_store_explicit(address,value,memory_order_release);
  if(!dedicated) syscall(SYS_futex,address,FUTEX_WAKE_PRIVATE,1,NULL,NULL,0);
}
static void *lane_main(void *arg){
  struct lane *l=arg;
  cpu_set_t affinity; CPU_ZERO(&affinity); CPU_SET(l->id,&affinity);
  AssertFatal(pthread_setaffinity_np(pthread_self(),sizeof(affinity),&affinity)==0,"worker affinity failed");
  for(int done=0;;){
    await_change(&l->seq,done);
    done=atomic_load_explicit(&l->seq,memory_order_acquire);
    if(stop_team) break;
    AssertFatal(sched_getcpu()==l->id,"wrong worker CPU");
    task_fn(task_args[l->id]);
    l->calls++;
    post(&l->complete,done);
  }
  return NULL;
}
static void start_team(void){
  dedicated=getenv("R261_POLL")!=NULL;
  for(int i=1;i<4;i++){
    lanes[i].id=i;
    AssertFatal(pthread_create(&lanes[i].tid,NULL,lane_main,&lanes[i])==0,"worker start failed");
  }
  launched=1;
}
void rx_parallel(void (*fn)(void *),void *args,size_t stride){
  pthread_once(&team_once,start_team);
  AssertFatal(sched_getcpu()==0,"wrong team caller CPU");
  task_fn=fn;
  for(int i=0;i<4;i++) task_args[i]=(char *)args+i*stride;
  int seq=atomic_load(&lanes[1].seq)+1;
  for(int i=1;i<4;i++) post(&lanes[i].seq,seq);
  fn(task_args[0]); lanes[0].calls++;
  for(int i=1;i<4;i++){
    int old=atomic_load_explicit(&lanes[i].complete,memory_order_acquire);
    if(old!=seq) await_change(&lanes[i].complete,old);
  }
}
__attribute__((destructor)) static void finish_team(void){
  if(launched){
    stop_team=1;
    for(int i=1;i<4;i++)post(&lanes[i].seq,atomic_load(&lanes[i].seq)+1);
    for(int i=1;i<4;i++)pthread_join(lanes[i].tid,NULL);
  }
  fprintf(stderr,"RX_TEAM_CALLS %u %u %u %u\n",lanes[0].calls,lanes[1].calls,lanes[2].calls,lanes[3].calls);
}

