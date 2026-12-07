/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Socket-wide IMC counts bracket one RX service. Linux exports raw event
   encoding and MiB scaling. Preserve scheduling coverage and observer time. */
#include <errno.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <inttypes.h>
static const char *imc_events[]={"cas_count_read_sch0","cas_count_read_sch1","cas_count_write_sch0","cas_count_write_sch1"};
struct mem_group {uint64_t n,enabled,running,c[4];};
static int cpu_msr=-1;
struct mem_snap {uint64_t aperf,mperf,smi;int freq_ok,smi_ok;struct mem_group count;struct rusage usage;uint64_t time;};
struct mem_slot {struct mem_snap a,b;};
static struct mem_slot mem_slots[200];
static int mem_fds[4]={-1,-1,-1,-1},mem_enabled,mem_slots_n,imc_errno;
static uint64_t mem_now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;}
static void mem_init(void){
  cpu_msr=open("/dev/cpu/0/msr",O_RDONLY|O_CLOEXEC);
  const char *root="/sys/bus/event_source/devices/uncore_imc";
  char path[256]; unsigned type;snprintf(path,sizeof(path),"%s/type",root);
  FILE *f=fopen(path,"r");if(!f){imc_errno=errno;return;}
  int ok=fscanf(f,"%u",&type);fclose(f);if(ok!=1){imc_errno=EINVAL;return;}
  for(int i=0;i<4;i++){
    unsigned ev,mask;double scale;char unit[12];
    snprintf(path,sizeof(path),"%s/events/%s",root,imc_events[i]);f=fopen(path,"r");
    if(!f){imc_errno=errno;return;}ok=fscanf(f,"event=%x,umask=%x",&ev,&mask);fclose(f);
    if(ok!=2 || mask>255){imc_errno=EINVAL;return;}
    snprintf(path,sizeof(path),"%s/events/%s.scale",root,imc_events[i]);f=fopen(path,"r");
    if(!f){imc_errno=errno;return;}ok=fscanf(f,"%lf",&scale);fclose(f);
    if(ok!=1 || scale*1048576.!=64.){imc_errno=EINVAL;return;}
    snprintf(path,sizeof(path),"%s/events/%s.unit",root,imc_events[i]);f=fopen(path,"r");
    if(!f){imc_errno=errno;return;}ok=fscanf(f,"%11s",unit);fclose(f);if(ok!=1 || strcmp(unit,"MiB")){imc_errno=EINVAL;return;}
    struct perf_event_attr attr={.type=type,.size=sizeof(attr),.config=ev|((uint64_t)mask<<8),.disabled=(i==0),
      .read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING};
    mem_fds[i]=syscall(SYS_perf_event_open,&attr,-1,0,i?mem_fds[0]:-1,PERF_FLAG_FD_CLOEXEC);
    if(mem_fds[i]<0){imc_errno=errno;return;}
  }
  if(ioctl(mem_fds[0],PERF_EVENT_IOC_ENABLE,PERF_IOC_FLAG_GROUP)<0){imc_errno=errno;return;}
  mem_enabled=1;
}
static void mem_snapshot(struct mem_snap *s){
  if(cpu_msr>=0){
    s->freq_ok=pread(cpu_msr,&s->aperf,8,0xe8)==8 && pread(cpu_msr,&s->mperf,8,0xe7)==8;
    s->smi_ok=pread(cpu_msr,&s->smi,8,0x34)==8;
  }
  getrusage(RUSAGE_THREAD,&s->usage);
  if(mem_enabled && (read(mem_fds[0],&s->count,sizeof(s->count))!=sizeof(s->count) || s->count.n!=4)){imc_errno=errno?errno:EIO;mem_enabled=0;}
  s->time=mem_now();
}
static void cold_wave(const void *samples,size_t bytes){
  {
    uintptr_t lo=(uintptr_t)samples,hi=lo+bytes;
    for(uintptr_t p=lo&~(uintptr_t)63;p<hi;p+=64)__asm__ volatile("clflushopt (%0)"::"r"(p):"memory");
  }
  __asm__ volatile("sfence":::"memory");
}
__attribute__((destructor)) static void mem_report(void){
  if(!mem_slots_n)return;
  FILE *f=fopen("memory.csv","w");if(!f)abort();
  fprintf(f,"idx,begin_ns,end_ns,enabled_ns,running_ns,read_lines,write_lines,main_involuntary,main_voluntary,minor_fault,major_fault,imc_ok,imc_errno,cpu0_aperf,cpu0_mperf,cpu0_smi\n");
  for(int i=0;i<mem_slots_n;i++){
    struct mem_snap *a=&mem_slots[i].a,*b=&mem_slots[i].b;
    fprintf(f,"%d,%llu,%llu,%llu,%llu,%llu,%llu,%ld,%ld,%ld,%ld,%d,%d,%llu,%llu,%lld\n",i,
      (unsigned long long)a->time,(unsigned long long)b->time,(unsigned long long)(b->count.enabled-a->count.enabled),(unsigned long long)(b->count.running-a->count.running),
      (unsigned long long)(b->count.c[0]-a->count.c[0]+b->count.c[1]-a->count.c[1]),(unsigned long long)(b->count.c[2]-a->count.c[2]+b->count.c[3]-a->count.c[3]),
      b->usage.ru_nivcsw-a->usage.ru_nivcsw,b->usage.ru_nvcsw-a->usage.ru_nvcsw,b->usage.ru_minflt-a->usage.ru_minflt,b->usage.ru_majflt-a->usage.ru_majflt,mem_enabled,imc_errno,(unsigned long long)(a->freq_ok && b->freq_ok ? b->aperf-a->aperf : 0),(unsigned long long)(a->freq_ok && b->freq_ok ? b->mperf-a->mperf : 0),a->smi_ok && b->smi_ok ? (long long)(b->smi-a->smi) : -1ll);
  }
  fclose(f);if(cpu_msr>=0)close(cpu_msr);for(int i=0;i<4;i++)if(mem_fds[i]>=0)close(mem_fds[i]);
}
