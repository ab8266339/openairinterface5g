/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include <dlfcn.h>
#include "f63_ldpc_abi.h"
#include "t6z_layout.h"

typedef struct {
    t5q_graphs graphs;
    const t5q_graph *g;
    t5q_native_plan_f41 *plan;
    t5q_work work;
    f63_ldpc_ops ops;
} provider_t;

static int ours_init(provider_t *p,int local,int cpu)
{
    const char *shared="/opt/oai/k3_port/service_integration_candidate_f47_q1_01/data";
    char csv[400],legacy[400],err[256];
    snprintf(csv,sizeof(csv),"%s/5G_bg1.csv",shared);
    snprintf(legacy,sizeof(legacy),"%s/bg1_z384.h",shared);
    if(t5q_graph_load(csv,legacy,&p->graphs,err,sizeof(err))) return -1;
    p->g=t5q_graph_by_z(&p->graphs,384);
    if(!p->g || t5q_native_f41_plan_create(p->g,&p->plan)) return -2;
    const char *lib="/opt/oai/k3_port/f63_aal_20261117/ldpc/libf63_ldpc_vla.so";
    const char *sym="f63_vla_fill_ops";
    if(cpu>=8){
        lib="/opt/oai/k3_port/f63_aal_20261117/ldpc/libf63_ldpc_v1024_fast.so";
        sym="f63_v1024_fast_fill_ops";
    }
    void *d=dlopen(lib,RTLD_NOW|RTLD_LOCAL);
    if(!d){fprintf(stderr,"%s\n",dlerror()); return -3;}
    int (*fill)(f63_ldpc_ops *)=dlsym(d,sym);
    if(!fill || fill(&p->ops)) return -4;
    void *mem;
    if(local){size_t n=0;mem=core_mem_get(&n);if(n!=393216 || !mem) return -5;}
    else if(posix_memalign(&mem,128,393216)) return -6;
    p->work.z=384;
    p->work.lstride=T6Z_LSTRIDE(384);
    p->work.rstride=T6Z_RSTRIDE(384);
    p->work.qstride=T6Z_QSTRIDE(384);
    uint8_t *b=mem;
    p->work.L=(int16_t *)(b+T6Z_OFF_L);
    p->work.R=(int8_t *)(b+T6Z_OFF_R(384));
    p->work.q=(int8_t *)(b+T6Z_OFF_Q(384));
    t5q_work_poison(&p->work);
    return 0;
}

static int ours_run(provider_t *p,int8_t *llr,uint8_t *bits,int cap)
{
    if(p->ops.prepare_i8(p->g,p->plan,&p->work,llr,26112) ||
       p->ops.kernel(p->g,p->plan,&p->work,cap) ||
       p->ops.export_packed(p->g,p->plan,&p->work,bits,1056,8448,0)!=1056) return -1;
    return cap;
}
