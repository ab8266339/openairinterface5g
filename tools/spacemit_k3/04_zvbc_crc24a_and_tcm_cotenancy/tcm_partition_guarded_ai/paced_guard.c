/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#define _GNU_SOURCE
static unsigned fixture;
#define main unused_f64_driver
#include "d5_seeded.c"
#undef main

void gemv_m1_fp16(const _Float16 *,const _Float16 *,_Float16 *,int,int);
void non_gemm_edge_slm_stages(_Float16 *,const _Float16 *,const _Float16 *,const _Float16 *,
                             const _Float16 *,_Float16 *,_Float16 *,int,int);
void dapp_scheduler_actor_fp16(const _Float16 *,const _Float16 *,const _Float16 *,_Float16 *,_Float16 *,int);

enum { PACE_SLOTS=20000, FIXTURES=32, WARM=80 };
static uint64_t nano(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}

static void *entry(const char *so,const char *name)
{
    void *handle=dlopen(so, RTLD_NOW|RTLD_LOCAL);
    void *fn=handle ? dlsym(handle,name) : NULL;
    if(!fn){ fprintf(stderr,"%s/%s: %s\n",so,name,dlerror()); exit(2); }
    return fn;
}

typedef struct {
    int n_ai, guard_crossings;
    uint64_t max_block, max_after_guard;
} record_t;

static void record(record_t *x,uint64_t t,uint64_t end,uint64_t guard)
{
    ++x->n_ai;
    if(end-t>x->max_block) x->max_block=end-t;
    if(end>guard) {
        ++x->guard_crossings;
        if(end-guard>x->max_after_guard) x->max_after_guard=end-guard;
    }
}

int main(int argc,char **argv)
{
    if(argc!=2 || (strcmp(argv[1],"baseline") && strcmp(argv[1],"ai"))) return 2;
    const int ai=!strcmp(argv[1],"ai");
    if(k3_reg_a100(15)) return 3;
    k3_tcm_t tcm={-1,-1,NULL};
    if(k3_tcm_open(&tcm)) return 4;

    d2_bailey_ops_t fft;
    d3_ops_t fe;
    d4_vec_ops_t bitstream;
    d5_ldpc_ops_t ldpc;
    ((int(*)(d2_bailey_ops_t *))entry("./libd2_bailey_n1024.so","d2_bailey_fill_ops"))(&fft);
    ((int(*)(d3_ops_t *))entry("./libd3_n1024.so","d3_n1024_fill_ops"))(&fe);
    ((int(*)(d4_vec_ops_t *))entry("./libd4_n1024_zvbc.so","d4_n1024_fill_ops"))(&bitstream);
    ((int(*)(d5_ldpc_ops_t *))entry("./libd5_ldpc_n1024.so","d5_n1024_fill_ops"))(&ldpc);

    int cpus[]={8,10};
    fec_pool_t pool;
    pool_warg_t args[MAX_POOL_W];
    d4_crc24a_consts_t crc;
    d4_crc24a_init_consts(&crc);
    if(fec_pool_init(&pool,1,1,2,cpus,tcm.base,&ldpc,bitstream.rr_pack,bitstream.crc24a_256b,&crc,args)) return 5;

    slot_e2e_ctx_t slots[FIXTURES];
    d2_scalar_plan_t *inverse=malloc(sizeof(*inverse));
    int16_t *grid=calloc(14*2*1024,sizeof(*grid));
    if(!inverse || !grid || d2_scalar_fft_init(inverse,1024,+1)) return 6;
    const int k0=(1024-600)/2;
    for(fixture=0;fixture<FIXTURES;++fixture) {
        slot_e2e_ctx_t *s=&slots[fixture];
        init_slot_e2e_ctx(s,20,1024,50,2,224,2);
        for(int i=0;i<12;++i)
            memcpy(grid+2*(1024*i+k0),s->rx_grid+2*i*600,2*600*sizeof(int16_t));
        d2_scalar_fft_slot14(inverse,grid,s->fft_in);
    }
    free(grid); free(inverse);

    uint8_t *hp=tcm.base+7*K3_TCM_BLOCK;
    float *fft_scratch=(float *)hp;
    d2_bailey_plan_t *plan=(d2_bailey_plan_t *)(hp+65536);
    float *fe_work=(float *)(hp+131072);
    d5_ldpc_plan_t dplan;
    if(d2_bailey_plan_init(plan,1024,-1)||d5_ldpc_plan_init(&dplan,224,1)) return 7;

    _Float16 *weight=(_Float16 *)(tcm.base+4*K3_TCM_BLOCK);
    _Float16 *kv=weight+512*512;
    _Float16 *x=(_Float16 *)(tcm.base+6*K3_TCM_BLOCK);
    _Float16 *y=x+512, *q=y+512, *cs=q+512, *sn=cs+256, *wr=sn+256;
    _Float16 *sc=wr+512,*ffn=sc+2048, *f=ffn+1024, *u=f+128*16, *a=u+128*32;
    _Float16 *w1=a+128*8, *w2=w1+16*32;
    uint64_t seed=0x20261121;
    for(size_t i=0;i<512*512+256*64*8;++i)
        weight[i]=(_Float16)(((int)(f64_splitmix64(&seed)%201)-100)/900.0f);
    for(size_t i=0;i<(size_t)(w2+32*8-x);++i)
        x[i]=(_Float16)(((int)(f64_splitmix64(&seed)%201)-100)/900.0f);
    for(int i=0;i<256;++i){ cs[i]=(_Float16)cosf(.071f*i); sn[i]=(_Float16)sinf(.071f*i); }
    for(int i=0;i<512;++i) wr[i]=(_Float16)(.85f+.3f*((i%17)/16.0f));

    unsigned int bytes=(22*224)/8;
    int errors=0;
    uint64_t hint[3]={0};
    uint64_t base=0;
    char *buffer=malloc(2*1024*1024);
    if(!buffer) return 8;
    setvbuf(stdout,buffer,_IOFBF,2*1024*1024);
    puts("arm,slot,phy_ns,slot_finish_ns,ai_blocks,guard_crossings,max_block_ns,max_after_guard_ns,fixture,decode_fail");
    for(int i=-WARM;i<PACE_SLOTS;++i) {
        slot_e2e_ctx_t *s=&slots[(i+WARM)%FIXTURES];
        if(i==0) base=nano()+1000000;
        uint64_t start=i<0?nano():base+(uint64_t)i*500000;
        while(nano()<start) asm volatile("" ::: "memory");
        if(fft.run_slot14(plan,s->fft_in,s->fft_out,fft_scratch)) return 9;
        for(int sym=0;sym<12;++sym)
            memcpy(s->rx_grid+2*sym*600,s->fft_out+2*(sym*1024+k0),2*600*sizeof(int16_t));
        fe.siso_fe(s->n_re,s->qm,.01f,s->rx_grid,s->ta_rot,s->dmrs_pilots,s->fe_llr,fe_work);
        fec_pool_run_burst(&pool,&dplan,1,s->C,5,1,s->E_cb,s->qm,s->cb_llr_ptrs,s->cb_packed_out,s->crc_rem);
        uint64_t done=nano();
        int bad=0;
        for(int c=0;c<s->C;++c) bad+=s->crc_rem[c] || memcmp(s->cb_msg_gold[c],s->cb_packed_out[c],bytes);
        errors+=bad;
        if(i<0) {
            if(bad){ fprintf(stderr,"fixture %d self-check failed (%d)\n",(i+WARM)%FIXTURES,bad); return 10; }
            if(ai) {
                uint64_t t=nano();
                dapp_scheduler_actor_fp16(f,w1,w2,u,a,128);
                uint64_t end=nano();
                if(end-t>hint[0]) hint[0]=end-t;
                t=nano();
                gemv_m1_fp16(x,weight,y,512,512);
                memcpy(q,x,512*sizeof(*q));
                non_gemm_edge_slm_stages(q,cs,sn,wr,kv,sc,ffn,512,256);
                end=nano();
                if(end-t>hint[1]) hint[1]=end-t;
                t=nano();
                memcpy(q,x,512*sizeof(*q));
                non_gemm_edge_slm_stages(q,cs,sn,wr,kv,sc,ffn,512,256);
                end=nano();
                if(end-t>hint[2]) hint[2]=end-t;
            }
            continue;
        }
        uint64_t g=start+465000, t;
        record_t observed={0};
        if(ai) {
            t=nano();
            if(t+hint[0]+8000<g) {
                dapp_scheduler_actor_fp16(f,w1,w2,u,a,128);
                record(&observed,t,nano(),g);
            }
            while((t=nano())+hint[1]+14000<g) {
                gemv_m1_fp16(x,weight,y,512,512);
                memcpy(q,x,512*sizeof(*q));
                non_gemm_edge_slm_stages(q,cs,sn,wr,kv,sc,ffn,512,256);
                record(&observed,t,nano(),g);
            }
            while((t=nano())+hint[2]+12000<g) {
                memcpy(q,x,512*sizeof(*q));
                non_gemm_edge_slm_stages(q,cs,sn,wr,kv,sc,ffn,512,256);
                record(&observed,t,nano(),g);
            }
        }
        uint64_t finish=nano();
        printf("%s,%d,%lu,%lu,%d,%d,%lu,%lu,%d,%d\n",argv[1],i,done-start,finish-start,
               observed.n_ai,observed.guard_crossings,observed.max_block,observed.max_after_guard,
               (i+WARM)%FIXTURES,bad);
    }
    fflush(stdout);
    fprintf(stderr,"decode_fail=%d hints_ns=%lu/%lu/%lu\n",errors,hint[0],hint[1],hint[2]);
    fec_pool_destroy(&pool);
    k3_tcm_close(&tcm);
    for(int i=0;i<FIXTURES;++i) free_slot_e2e_ctx(&slots[i]);
    return errors?11:0;
}
