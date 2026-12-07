/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#define _GNU_SOURCE
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* SpacemiT K3 BSP k3-br-v1.0.5, drivers/dma/ai_dma.h and ai_dma_dev.c. */
struct pack_params {
    size_t k_size,m_size,kr_size,mr_size;
    bool pack,transpose;
    unsigned int pad_value,element;
};
struct transfer {
    void *src,*dst;
    pid_t pid;
    bool scatter;
    size_t size;
    struct pack_params packing;
};
struct request {
    struct transfer params;
    unsigned int status;
} __attribute__((aligned(64)));

_Static_assert(offsetof(struct request,status)==80 && sizeof(struct request)==128, "unexpected ABI");
enum { FREE, SUBMIT, PROCESS, DONE };

static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}

static void flush_dram(void *buf,size_t n,size_t block)
{
    for (size_t i=0;i<n;i+=block)
        asm volatile("cbo.flush (%0)" :: "r"((char *)buf+i) : "memory");
    asm volatile("fence iorw,iorw" ::: "memory");
}

static uint8_t pattern(size_t i,unsigned int s)
{
    uint32_t x = (uint32_t)i*0x9e3779b1u + s*0x85ebca77u + 0x20261121u;
    return (x^(x>>13)^(x>>21)) & 255;
}

static void *open_map(const char *name,size_t bytes,int *fd)
{
    *fd=open(name,O_RDWR);
    if(*fd<0) { perror(name); exit(2); }
    void *p=mmap(NULL,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,*fd,0);
    if(p==MAP_FAILED) { perror(name); exit(3); }
    return p;
}

int main(int argc,char **argv)
{
    if(argc!=3) return 2;
    size_t size=strtoul(argv[1],NULL,10), line=strtoul(argv[2],NULL,10);
    if((size!=4096 && size!=65536 && size!=262144) ||
       (line!=32 && line!=64 && line!=128)) return 2;
    int tcm_fd,dram_fd,list_fd,msi_fd;
    uint8_t *tcm=open_map("/dev/tcm",size,&tcm_fd);
    uint8_t *dram=open_map("/dev/ai_dma",size,&dram_fd);
    struct request *req=open_map("/dev/aidma_list",4096,&list_fd);
    volatile unsigned int *doorbell=open_map("/dev/dma_msi",4096,&msi_fd);
    unsigned int hwirq;
    if(ioctl(msi_fd,0,&hwirq)<0 || hwirq==0) { perror("MSI query"); return 4; }
    puts("direction,bytes,sample,ns,mismatches");
    fflush(stdout);
    for(int d=0;d<2;++d) {
        uint8_t *src=d?tcm:dram,*dst=d?dram:tcm;
        for(int s=-2;s<31;++s) {
            for(size_t i=0;i<size;++i){ uint8_t b=pattern(i,s+2); src[i]=b; dst[i]=b^255; }
            flush_dram(dram,size,line);
            req->params=(struct transfer){.src=src,.dst=dst,.pid=getpid(),.size=size};
            uint64_t t=now_ns();
            __atomic_store_n(&req->status,SUBMIT,__ATOMIC_RELEASE);
            asm volatile("fence iorw,iorw" ::: "memory");
            *doorbell=hwirq;
            uint64_t end;
            do {
                end=now_ns();
                if(end-t>20000000){
                    fprintf(stderr,"DMA timeout, direction=%d status=%u\n",d,
                            __atomic_load_n(&req->status,__ATOMIC_ACQUIRE));
                    fflush(stderr);
                    if(__atomic_load_n(&req->status,__ATOMIC_ACQUIRE)!=DONE) sleep(3);
                    return 5;
                }
            } while(__atomic_load_n(&req->status,__ATOMIC_ACQUIRE)!=DONE);
            asm volatile("fence iorw,iorw" ::: "memory");
            __atomic_store_n(&req->status,FREE,__ATOMIC_RELEASE);
            flush_dram(dram,size,line);
            unsigned errors=0;
            for(size_t i=0;i<size;++i) errors+=dst[i]!=pattern(i,s+2);
            if(s>=0 || errors) printf("%s,%zu,%d,%lu,%u\n",d?"tcm_to_dram":"dram_to_tcm",size,s,end-t,errors);
            if(errors) return 6;
        }
    }
    return 0;
}
