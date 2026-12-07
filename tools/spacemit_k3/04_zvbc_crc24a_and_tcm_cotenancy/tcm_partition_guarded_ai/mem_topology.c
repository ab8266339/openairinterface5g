/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <riscv_vector.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include "f64_3gpp_bg_tables.h"
#include "d5_ldpc_abi.h"
extern int d5_n1024_fill_ops(d5_ldpc_ops_t *);

enum { BLOCK=384*1024, TCM_BYTES=8*BLOCK, SAMPLES=41, DRAM_BYTES=64*1024*1024 };
enum mode { CELL, TCM, DRAM, LDPC };
typedef struct {
    int cpu, block;
    enum mode mode;
    uint8_t *shared;
    pthread_barrier_t *barrier;
    uint64_t start[SAMPLES], end[SAMPLES], rd[SAMPLES], wr[SAMPLES], lat[SAMPLES];
    int result;
} worker_t;

static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}

static uint32_t rng(uint32_t *x)
{
    *x ^= *x << 13;
    *x ^= *x >> 17;
    *x ^= *x << 5;
    return *x;
}

static void read_stream(const uint8_t *p, size_t n)
{
    size_t vl;
    asm volatile("vsetvli %0,zero,e8,m1,ta,ma" : "=r"(vl));
    for (size_t offset=0; offset<n; offset+=4*vl) {
        asm volatile("vle8.v v8,(%0)\n\tvle8.v v9,(%1)\n\tvle8.v v10,(%2)\n\tvle8.v v11,(%3)"
                     :: "r"(p+offset), "r"(p+offset+vl), "r"(p+offset+2*vl), "r"(p+offset+3*vl)
                     : "v8", "v9", "v10", "v11", "memory");
    }
    asm volatile("fence r,rw" ::: "memory");
}

static void write_stream(uint8_t *p, size_t n, unsigned char salt)
{
    size_t vl = __riscv_vsetvlmax_e8m1();
    vuint8m1_t pattern = __riscv_vadd_vx_u8m1(__riscv_vid_v_u8m1(vl), salt, vl);
    for (size_t offset=0; offset<n; offset+=4*vl) {
        __riscv_vse8_v_u8m1(p+offset, pattern, vl);
        __riscv_vse8_v_u8m1(p+offset+vl, pattern, vl);
        __riscv_vse8_v_u8m1(p+offset+2*vl, pattern, vl);
        __riscv_vse8_v_u8m1(p+offset+3*vl, pattern, vl);
    }
    asm volatile("fence w,rw" ::: "memory");
}

static void chase(uint8_t *p, uint64_t *lat)
{
    enum { LINES=BLOCK/64 };
    uint32_t order[LINES], state=0x20261121;
    for (int i=0;i<LINES;++i) order[i]=i;
    for (int i=LINES-1;i>0;--i) {
        int j=rng(&state)%(i+1);
        uint32_t swap=order[i]; order[i]=order[j]; order[j]=swap;
    }
    for (int i=0;i<LINES;++i) *(uint32_t *)(p+64*order[i])=64*order[(i+1)%LINES];
    uint32_t k=0;
    for (int s=-3;s<SAMPLES;++s) {
        uint64_t t=now_ns();
        for (int i=0;i<LINES;++i) k=*(volatile uint32_t *)(p+k);
        uint64_t dt=now_ns()-t;
        if (s>=0) lat[s]=dt;
    }
    if (k!=0) abort();
}

static uint8_t *map_tcm(void)
{
    int fd=open("/dev/tcm", O_RDWR);
    if (fd<0) { perror("open tcm"); exit(5); }
    void *ptr=mmap(NULL, TCM_BYTES, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr==MAP_FAILED) { perror("mmap tcm"); exit(6); }
    return ptr;
}

static void *worker(void *arg)
{
    worker_t *w=arg;
    if (sched_getcpu()!=w->cpu) { fprintf(stderr,"wrong affinity"); exit(4); }
    size_t n=w->mode==DRAM ? DRAM_BYTES : BLOCK;
    uint8_t *p=w->shared ? w->shared+w->block*BLOCK : aligned_alloc(64,n);
    if (!p) { perror("buffer"); exit(7); }
    if (w->mode==CELL) {
        fprintf(stderr,"scalar_read cpu=%d block=%d\n",w->cpu,w->block);
        uint32_t prior=*(volatile uint32_t *)p;
        fprintf(stderr,"scalar_write prior=%" PRIu32 "\n",prior);
        chase(p,w->lat);
        fprintf(stderr,"vector_rw\n");
    } else if (w->mode!=LDPC) {
        write_stream(p,n,0x42);
    }
    if (w->mode==LDPC) {
        enum {Z=384, K=22*Z, N=68*Z, PIECES=24};
        uint8_t *scratch=p;
        int8_t (*llr)[N]=malloc(sizeof(int8_t[PIECES][N]));
        uint8_t (*msg)[K]=malloc(sizeof(uint8_t[PIECES][K]));
        uint8_t *code=malloc(N);
        uint8_t out[PIECES][K/8];
        if (!llr || !msg || !code) exit(8);
        uint32_t state=0x20261121;
        for (int cb=0;cb<PIECES;++cb) {
            for (int j=0;j<K;++j) msg[cb][j]=rng(&state)&1;
            if (f64_bg1_encode_bits(Z,msg[cb],code) || f64_bg1_check_syndrome(Z,code)) exit(9);
            for (int j=0;j<N;++j) llr[cb][j]=j<2*Z ? 0 : (code[j] ? -25 : 25);
        }
        d5_ldpc_ops_t ops = {0};
        d5_ldpc_plan_t plan;
        d5_ldpc_work_t work;
        if (d5_n1024_fill_ops(&ops) || d5_ldpc_plan_init(&plan,Z,1) || d5_work_bytes(Z)>BLOCK) exit(10);
        d5_bind_work_mem(&work,Z,scratch);
        for (int s=-3;s<SAMPLES;++s) {
            pthread_barrier_wait(w->barrier);
            uint64_t start=now_ns();
            for (int cb=0;cb<PIECES;++cb)
                ops.decode_1cb(&plan,&work,llr[cb],5,out[cb]);
            uint64_t end=now_ns();
            if (s>=0) { w->start[s]=start; w->end[s]=end; }
            for (int cb=0;cb<PIECES;++cb) for (int b=0;b<K;++b)
                if (((out[cb][b>>3]>>(7-(b&7)))&1)!=msg[cb][b]) ++w->result;
            pthread_barrier_wait(w->barrier);
        }
        free(code);
        free(msg);
        free(llr);
        return NULL;
    }
    for (int s=-3;s<SAMPLES;++s) {
        if(w->barrier) pthread_barrier_wait(w->barrier);
        uint64_t t=now_ns();
        read_stream(p,n);
        uint64_t mid=now_ns();
        if(w->barrier) pthread_barrier_wait(w->barrier);
        uint64_t t2=now_ns();
        write_stream(p,n,(unsigned char)(0x42+s));
        uint64_t end=now_ns();
        if (p[1]!=(unsigned char)(0x43+s)) ++w->result;
        if (s>=0) {
            w->start[s]=t; w->end[s]=mid;
            w->rd[s]=t2; w->wr[s]=end;
        }
    }
    if (!w->shared) free(p);
    return NULL;
}

int main(int argc,char **argv)
{
    if (argc != 5) return 2;
    int synchronizer = open(argv[4], O_RDWR);
    if (synchronizer < 0) { perror("sync open"); return 2; }
    pthread_barrier_t *barrier = mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_SHARED, synchronizer, 0);
    close(synchronizer);
    if (barrier == MAP_FAILED) { perror("sync mmap"); return 2; }
    if (!strcmp(argv[1],"init")) {
        pthread_barrierattr_t attr;
        pthread_barrierattr_init(&attr);
        pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
        return pthread_barrier_init(barrier,&attr,(unsigned)atoi(argv[2]));
    }
    enum mode mode;
    if (!strcmp(argv[1],"cell")) mode=CELL;
    else if (!strcmp(argv[1],"tcm")) mode=TCM;
    else if (!strcmp(argv[1],"dram")) mode=DRAM;
    else if (!strcmp(argv[1],"ldpc")) mode=LDPC;
    else return 2;
    uint8_t *shared=mode!=DRAM ? map_tcm() : NULL;
    int cpu=atoi(argv[2]), block=atoi(argv[3]);
    if (cpu<0 || cpu>15 || (mode!=DRAM && (block<0 || block>7))) return 2;
    worker_t w=(worker_t){.cpu=cpu,.block=block,.mode=mode,.shared=shared,.barrier=barrier};
    worker(&w);
    printf("sample,cpu,block,lat_ns,read_start,read_end,write_start,write_end,verify_errors\n");
    for(int j=0;j<SAMPLES;++j)
        printf("%d,%d,%d,%.5f,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%d\n",j,w.cpu,w.block,
               w.lat[j]/(double)(BLOCK/64),w.start[j],w.end[j],w.rd[j],w.wr[j],w.result);
    return 0;
}
