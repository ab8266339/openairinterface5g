/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { BLOCK=393216, CELLS=BLOCK/64, SAMPLES=17 };

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return (uint64_t)ts.tv_sec*1000000000+ts.tv_nsec;
}
static uint32_t rand_u32(uint32_t *s)
{
    *s^=*s<<13; *s^=*s>>17; *s^=*s<<5;
    return *s;
}
static void vector_copy(void *d, const void *s)
{
    size_t n=32;
    asm volatile("vsetvli zero,%2,e8,m1,ta,ma\n\tvle8.v v8,(%1)\n\tvse8.v v8,(%0)\n\tfence iorw,iorw"
                 ::"r"(d),"r"(s),"r"(n):"v8","memory");
}
static unsigned mismatches(const uint8_t *p,unsigned seed)
{
    unsigned bad=0;
    uint32_t rand=seed;
    for(int i=0;i<32;++i) bad += p[i]!=(uint8_t)rand_u32(&rand);
    return bad;
}
static void fill(uint8_t *p,unsigned seed)
{
    uint32_t r=seed;
    for(int i=0;i<32;++i) p[i]=(uint8_t)rand_u32(&r);
}
int main(int argc,char **argv)
{
    if(argc!=3)return 2;
    int bank=atoi(argv[1]),phase=atoi(argv[2]);
    if(bank<0||bank>7||phase<0||phase>2)return 2;
    int fd=open("/dev/tcm",O_RDWR);
    if(fd<0)return 3;
    uint8_t *p=mmap(NULL,BLOCK,PROT_READ|PROT_WRITE,MAP_SHARED,fd,(off_t)bank*BLOCK);
    if(p==MAP_FAILED)return 4;
    if(phase==0){
        uint32_t state=0x20261121,order[CELLS];
        for(int i=0;i<CELLS;++i) order[i]=i;
        for(int i=CELLS-1;i>0;--i) {
            unsigned j=rand_u32(&state)%(i+1);
            uint32_t t=order[i];order[i]=order[j];order[j]=t;
        }
        for(int i=0;i<CELLS;++i) *(volatile uint32_t *)(p+64*order[i])=64*order[(i+1)%CELLS];
        fill(p+32,0x20261121);
        fill(p+96,0x20261123);
        fill(p+160,0x20261124);
        asm volatile("fence iorw,iorw":::"memory");
    } else if(phase==1) {
        const uint64_t expected=64ULL*(CELLS-1)*CELLS/2;
        printf("scalar_read_mismatch=%u\n",mismatches(p+32,0x20261121));fflush(stdout);
        _Alignas(64) uint8_t q[32],a[32];
        vector_copy(q,p+32);
        printf("vector_read_mismatch=%u\n",mismatches(q,0x20261121));fflush(stdout);
        for(int s=0;s<SAMPLES;++s){
            uint32_t ptr=0;
            uint64_t sum=0,t=now_ns();
            for(int i=0;i<CELLS;++i){ptr=*(volatile uint32_t *)(p+ptr);sum+=ptr;if(ptr>=BLOCK)return 7;}
            uint64_t elapsed=now_ns()-t;
            if(ptr || sum!=expected) {puts("chase_validation_failed=1");return 8;}
            printf("chase_ns=%.6f\n",elapsed/(double)CELLS);
        }
        fill(p+96,0x20261126);
        fill(a,0x20261127);
        vector_copy(p+160,a);
        printf("same_core_scalar_write_mismatch=%u\n",mismatches(p+96,0x20261126));
        printf("same_core_vector_write_mismatch=%u\n",mismatches(p+160,0x20261127));
    } else {
        printf("a100_confirms_x100_scalar_write_mismatch=%u\n",mismatches(p+96,0x20261126));
        printf("a100_confirms_x100_vector_write_mismatch=%u\n",mismatches(p+160,0x20261127));
    }
    return 0;
}
