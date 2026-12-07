/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <string.h>
#include <stdlib.h>
#include <pthread.h>
#include <fcntl.h>
#include <sys/mman.h>
#include "common/utils/LOG/log.h"
#include "common/utils/threadPool/core_mem.h"
#include "openair1/PHY/CODING/coding_defs.h"
#include "openair1/PHY/CODING/nrLDPC_extern.h"
#include "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_types.h"
int32_t LDPCdecoder(t_nrLDPC_dec_params *,int8_t *,uint8_t *,t_nrLDPC_time_stats *,decode_abort_t *);

#ifdef OUR_F63
#include "f63_comparison_provider.inc"
#endif

static uint64_t ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
int main(int argc,char **argv)
{
    if(argc!=9) return 2;
    int core_id=atoi(argv[5]),ncore=atoi(argv[6]),bg=atoi(argv[2]),cap=atoi(argv[3]);
    logInit();
    size_t tcm=atoi(argv[4])?core_mem_claim():0;
    if(atoi(argv[4]) && tcm!=393216) return 3;
    unsigned long vlenb;
    asm volatile("csrr %0,vlenb" : "=r"(vlenb));
    fprintf(stderr,"CPU=%d vlenb=%lu claimed=%zu\n",sched_getcpu(),vlenb,tcm);
    FILE *f=fopen(argv[1],"rb");
    FILE *out=fopen(argv[8],"w");
    int sfd=open(argv[7],O_RDWR);
    pthread_barrier_t *barrier=mmap(NULL,4096,PROT_READ|PROT_WRITE,MAP_SHARED,sfd,0);
    if(!f||!out||barrier==MAP_FAILED) return 4;
    t_nrLDPC_dec_params p={.BG=bg,.Z=384,.R=bg==1?13:15,.numMaxIter=cap,
        .outMode=nrLDPC_outMode_BIT,.Kprime=(bg==1?8448:3840),.n_segments=1};
#ifdef OUR_F63
    provider_t local={0};
    if(bg!=1 || ours_init(&local, atoi(argv[4]), sched_getcpu())) return 7;
#else
    t_nrLDPC_time_stats prof={0};
#endif
    int stride=sizeof(int8_t[68*384])+p.Kprime/8;
    int8_t llr[8][68*384] __attribute__((aligned(128)));
    uint8_t gold[8][1056], bits[8][8448] __attribute__((aligned(128)));
    decode_abort_t ab;
    init_abort(&ab);
    fprintf(out,"batch,cb,start_ns,end_ns,ret,bad\n");
    for(int batch=0;batch<32;++batch){
        for(int cb=core_id;cb<8;cb+=ncore) {
            if(fseek(f,((long)batch*8+cb)*stride,SEEK_SET) ||
               fread(llr[cb],1,sizeof(llr[cb]),f)!=sizeof(llr[cb]) ||
               fread(gold[cb],1,p.Kprime/8,f)!=(size_t)p.Kprime/8) return 5;
        }
        pthread_barrier_wait(barrier);
        uint64_t t[8],end[8];
        int iter[8];
        for(int cb=core_id;cb<8;cb+=ncore){
            set_abort(&ab,false);
            t[cb]=ns();
#ifdef OUR_F63
            iter[cb]=ours_run(&local,llr[cb],bits[cb],cap);
#else
            iter[cb]=LDPCdecoder(&p,llr[cb],bits[cb],&prof,&ab);
#endif
            if(iter[cb]<0) return 8;
            end[cb]=ns();
        }
        pthread_barrier_wait(barrier);
        if(batch>=2) for(int cb=core_id;cb<8;cb+=ncore)
            fprintf(out,"%d,%d,%lu,%lu,%d,%d\n",batch,cb,t[cb],end[cb],iter[cb],
                    !!memcmp(bits[cb],gold[cb],p.Kprime/8));
    }
    return 0;
}
