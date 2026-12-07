#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
"""Generate a fixed-fixture packer/wait-strategy ablation without changing the OAI tree."""
from pathlib import Path

base=Path("/opt/oai/k3_port/f64_oran_bench_20261118/track_k3")
s=Path("d5_seeded.c").read_text()
s="#include <linux/futex.h>\n#include <limits.h>\n"+s
p=s.index("static void *fec_worker_main")
q=s.index("static int fec_pool_init",p)
f=s[p:q]
needle='            __asm__ volatile("" ::: "memory");'
assert f.count(needle)==1
s=s[:p]+f.replace(needle,'''            if (enable_worker_block)
                syscall(SYS_futex, &p->gen, FUTEX_WAIT_PRIVATE, g, NULL, NULL, 0);
            else
                __asm__ volatile ("" ::: "memory");''')+s[q:]
anchor="    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'''
    if (enable_worker_block)
        syscall(SYS_futex, &p->gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);''')
anchor="    atomic_store_explicit(&p->stop, 1, memory_order_release);"
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'''
    if (enable_worker_block) {
        atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
        syscall(SYS_futex, &p->gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
    }''')
Path("d5_seeded_ablation.c").write_text(s)
s=Path("paced_guard.c").read_text().replace("static unsigned fixture;","static unsigned fixture;\nstatic int enable_worker_block;")
s=s.replace('#include "d5_seeded.c"','#include "d5_seeded_ablation.c"')
s=s.replace('    const int ai=!strcmp(argv[1],"ai");','''    const int ai=!strcmp(argv[1],"ai");
    enable_worker_block=getenv("AUDIT_BLOCK_WORKERS")!=NULL;
    const char *lib=getenv("AUDIT_LDPC_SO");
    if (!lib) lib="./libd5_ldpc_n1024.so";''')
s=s.replace('entry("./libd5_ldpc_n1024.so","d5_n1024_fill_ops")','entry(lib,"d5_n1024_fill_ops")')
s=s.replace("    uint64_t base=0;", "    uint64_t base=0;\n    struct timespec cpu0,cpu1;")
s=s.replace("        if(i==0) base=nano()+1000000;",'''        if(i==0) {
            base=nano()+1000000;
            clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&cpu0);
        }''')
s=s.replace('    fflush(stdout);\n    fprintf(stderr,"decode_fail=', '''    uint64_t actual_wall=nano()-base;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&cpu1);
    uint64_t cpu_ns=(uint64_t)(cpu1.tv_sec-cpu0.tv_sec)*1000000000+cpu1.tv_nsec-cpu0.tv_nsec;
    fprintf(stderr,"wall_ns=%lu cpu_ns=%lu core_equivalent=%.9f\\n",actual_wall,cpu_ns,cpu_ns/(double)actual_wall);
    fflush(stdout);
    fprintf(stderr,"decode_fail=''')
Path("paced_ablation.c").write_text(s)
dec=(base/"d5_ldpc_n1024.c").read_text()
begin=dec.index("    if (packed_22z_bytes) {")
end=dec.index("    return 0;",begin)
desc='''    if (packed_22z_bytes) {
        const int col_bytes = z >> 3;
        for (int c=0;c<D5_BG1_KB;++c) {
            const int16_t *col = L+c*fp->lstride;
            uint8_t *out=packed_22z_bytes+c*col_bytes;
            for (int i=0;i<col_bytes;++i) {
                unsigned bits=0;
                for (int j=0;j<8;++j) bits=(bits<<1)|(col[8*i+j]<0);
                out[i]=(uint8_t)bits;
            }
        }
    }
'''
Path("d5_scalar_packer.c").write_text(dec[:begin]+desc+dec[end:])
