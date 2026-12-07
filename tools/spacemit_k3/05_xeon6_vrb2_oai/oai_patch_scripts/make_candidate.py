#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
"""Create isolated candidate sources from the DU's pinned OAI source files.

This script never edits the live tree. It aborts if any anchor has drifted.
"""
from pathlib import Path
import hashlib
import sys

if len(sys.argv) != 7:
    raise SystemExit('usage: make_candidate.py COMP_SOURCE AAL_SOURCE ULSIM_SOURCE FP16_HEADER LLR_HEADER OUTDIR')
comp_path, aal_path, ulsim_path, header_path, llr_header_path, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=False)
comp = comp_path.read_text()
aal = aal_path.read_text()
ulsim = ulsim_path.read_text()

def replace_one(text, old, new):
    count = text.count(old)
    if count != 1:
        raise SystemExit(f'anchor count={count}: {old[:100]!r}')
    return text.replace(old, new, 1)

if hashlib.sha256(aal_path.read_bytes()).hexdigest() != 'ad6a5af2f7f5334f6a016f462bd2999745ea8e5a69ea3fb7348544edbbff38bb':
    raise SystemExit('AAL source hash mismatch')

comp = replace_one(comp, '#include "nr_channel_compensation.h"', '#include "nr_channel_compensation.h"\n#include "r261_fp16_comp.h"\n#include <stdlib.h>')
comp = replace_one(comp, '  for (int aatx = 0; aatx < nb_layers; aatx++) {\n    simde__m256i *rxComp_256', '  const int r261_fp16 = nb_layers == 1 && getenv("R261_FP16_RX") != NULL;\n  for (int aatx = 0; aatx < nb_layers; aatx++) {\n    simde__m256i *rxComp_256')
old='rxComp_256[i] = oai_mm256_cpx_mult_conj(chF_cpe256, rxF_256[i], output_shift);'
comp = replace_one(comp, old, 'rxComp_256[i] = r261_fp16 ? r261_fp16_conj_mul(chF_cpe256, rxF_256[i], output_shift) : oai_mm256_cpx_mult_conj(chF_cpe256, rxF_256[i], output_shift);')
old='const simde__m256i comp = oai_mm256_cpx_mult_conj(chF_cpe256, rxF_256[i], output_shift);'
comp = replace_one(comp, old, 'const simde__m256i comp = r261_fp16 ? r261_fp16_conj_mul(chF_cpe256, rxF_256[i], output_shift) : oai_mm256_cpx_mult_conj(chF_cpe256, rxF_256[i], output_shift);')

trace = r'''
#include <time.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#define R261_TRACE_CAP 65536
typedef struct { uint64_t enter,locked,scaled,prepared,burst_begin,burst_end,returned,freed,enq_ns,deq_ns; unsigned enq_calls,deq_calls,segments; } r261_row;
static r261_row r261_rows[R261_TRACE_CAP];
static unsigned r261_count, r261_dropped;
static r261_row *r261_cur;
static uint64_t r261_now(void) { struct timespec t; if (clock_gettime(CLOCK_MONOTONIC_RAW,&t)) return 0; return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec; }
static void r261_flush(void) {
  const char *p=getenv("R261_AAL_TRACE"); if (!p || !*p) return;
  FILE *f=fopen(p,"w"); if (!f) { perror("R261_AAL_TRACE"); return; }
  fprintf(f,"idx,segments,enter,locked,scaled,prepared,burst_begin,burst_end,returned,freed,enq_ns,deq_ns,enq_calls,deq_calls\n");
  for (unsigned i=0;i<r261_count;i++) { r261_row *r=&r261_rows[i];
    fprintf(f,"%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u\n", i,r->segments,(unsigned long long)r->enter,(unsigned long long)r->locked,(unsigned long long)r->scaled,(unsigned long long)r->prepared,(unsigned long long)r->burst_begin,(unsigned long long)r->burst_end,(unsigned long long)r->returned,(unsigned long long)r->freed,(unsigned long long)r->enq_ns,(unsigned long long)r->deq_ns,r->enq_calls,r->deq_calls);
  }
  fprintf(f,"# dropped=%u\n",r261_dropped); fclose(f);
}
'''
aal = replace_one(aal, '#define NR_LDPC_ENABLE_PARITY_CHECK', '#define NR_LDPC_ENABLE_PARITY_CHECK\n' + trace)
aal = replace_one(aal, 'static void\nllr_scaling(int16_t *llr, int llr_len, uint8_t *llr_scaled, int8_t llr_size, int8_t llr_decimal, int8_t nb_layers, int8_t Qm)\n{', '#include "r261_llr_scale.h"\nstatic void\nllr_scaling(int16_t *llr, int llr_len, uint8_t *llr_scaled, int8_t llr_size, int8_t llr_decimal, int8_t nb_layers, int8_t Qm)\n{\n  if (getenv("R261_AAL_FAST_SCALE")) { r261_llr_scaling(llr,llr_len,llr_scaled,llr_size,llr_decimal); return; }')
aal = replace_one(aal, 'int32_t nrLDPC_coding_shutdown()\n{', 'int32_t nrLDPC_coding_shutdown()\n{\n  r261_flush();')
aal = replace_one(aal, 'int32_t nrLDPC_coding_decoder(nrLDPC_slot_decoding_parameters_t *nrLDPC_slot_decoding_parameters)\n{\n  pthread_mutex_lock(&decode_mutex);', 'int32_t nrLDPC_coding_decoder(nrLDPC_slot_decoding_parameters_t *nrLDPC_slot_decoding_parameters)\n{\n  const int r261_on = getenv("R261_AAL_TRACE") != NULL;\n  const uint64_t r261_entry = r261_on ? r261_now() : 0;\n  pthread_mutex_lock(&decode_mutex);\n  r261_cur = NULL;\n  if (r261_on && r261_count < R261_TRACE_CAP) { r261_cur=&r261_rows[r261_count++]; r261_cur->enter=r261_entry; r261_cur->locked=r261_now(); } else if (r261_on) r261_dropped++;')
aal = replace_one(aal, '  /* It is not unlikely that l_ol becomes big enough to overflow the stack', '  if (r261_cur) r261_cur->segments = num_segments;\n\n  /* It is not unlikely that l_ol becomes big enough to overflow the stack')
aal = replace_one(aal, '  for (enum op_data_type type = DATA_INPUT; type < DATA_NUM_TYPES; ++type) {\n    ret = allocate_buffers_on_socket(queue_ops[type], num_segments * sizeof(struct rte_bbdev_op_data), socket_id);\n    AssertFatal(ret == 0, "Couldn\'t allocate memory for rte_bbdev_op_data structs");\n    ret = init_op_data_objs_dec', '  if (r261_cur) r261_cur->scaled=r261_now();\n  for (enum op_data_type type = DATA_INPUT; type < DATA_NUM_TYPES; ++type) {\n    ret = allocate_buffers_on_socket(queue_ops[type], num_segments * sizeof(struct rte_bbdev_op_data), socket_id);\n    AssertFatal(ret == 0, "Couldn\'t allocate memory for rte_bbdev_op_data structs");\n    ret = init_op_data_objs_dec')
aal = replace_one(aal, '  ret = start_pmd_dec(&active_dev, op_params, &data_buffers, nrLDPC_slot_decoding_parameters);', '  if (r261_cur) r261_cur->prepared=r261_now();\n  ret = start_pmd_dec(&active_dev, op_params, &data_buffers, nrLDPC_slot_decoding_parameters);\n  if (r261_cur) r261_cur->returned=r261_now();')
aal = replace_one(aal, '  pthread_mutex_unlock(&decode_mutex);\n  return 0;', '  if (r261_cur) r261_cur->freed=r261_now();\n  r261_cur=NULL;\n  pthread_mutex_unlock(&decode_mutex);\n  return 0;')
aal = replace_one(aal, '  if(ts_decode != NULL) start_meas(ts_decode);\n\n  uint16_t enq = 0, deq = 0;', '  if(ts_decode != NULL) start_meas(ts_decode);\n\n  if (r261_cur) r261_cur->burst_begin=r261_now();\n  uint16_t enq = 0, deq = 0;')
aal = replace_one(aal, '    enq += rte_bbdev_enqueue_ldpc_dec_ops(tp->dev_id, queue_id, &ops_enq[enq], num_to_enq);', '    uint64_t r261_t = r261_cur ? r261_now() : 0;\n    enq += rte_bbdev_enqueue_ldpc_dec_ops(tp->dev_id, queue_id, &ops_enq[enq], num_to_enq);\n    if (r261_cur) { r261_cur->enq_ns += r261_now()-r261_t; r261_cur->enq_calls++; }')
old='    deq += rte_bbdev_dequeue_ldpc_dec_ops(tp->dev_id, queue_id, &ops_deq[deq], enq - deq);'
assert aal.count(old)==2
new='    { uint64_t r261_t = r261_cur ? r261_now() : 0;\n      deq += rte_bbdev_dequeue_ldpc_dec_ops(tp->dev_id, queue_id, &ops_deq[deq], enq - deq);\n      if (r261_cur) { r261_cur->deq_ns += r261_now()-r261_t; r261_cur->deq_calls++; } }'
aal=aal.replace(old,new)
aal = replace_one(aal, '  // Stop timer\n  if(ts_decode != NULL) stop_meas(ts_decode);', '  if (r261_cur) r261_cur->burst_end=r261_now();\n  // Stop timer\n  if(ts_decode != NULL) stop_meas(ts_decode);')

(out/'nr_channel_compensation.c').write_text(comp)
(out/'nrLDPC_coding_aal.c').write_text(aal)
(out/'r261_fp16_comp.h').write_bytes(header_path.read_bytes())
(out/'r261_llr_scale.h').write_bytes(llr_header_path.read_bytes())
svc = r'''
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/syscall.h>
typedef struct { int frame,slot,trial,round,error,cpu_start,cpu_end; double snr; uint64_t input_hash,tx_hash,start,phy_start,end; } r261_service_row;
static r261_service_row r261_service[65536];
static unsigned r261_service_count, r261_service_lost;
static FILE *r261_iq_file;
static int r261_iq_write;
static uint64_t r261_iq_bytes;
static void r261_iq_exchange(void *data, size_t n) {
  if (!r261_iq_file) {
    const char *path=getenv("R261_IQ_PATH"), *mode=getenv("R261_IQ_MODE");
    if (!path || !mode || (strcmp(mode,"record") && strcmp(mode,"replay"))) { fprintf(stderr,"R261 IQ configuration missing\n"); exit(3); }
    r261_iq_write=!strcmp(mode,"record");
    r261_iq_file=fopen(path,r261_iq_write ? "wb" : "rb");
    if (!r261_iq_file) { perror("R261 IQ open"); exit(3); }
  }
  size_t actual = r261_iq_write ? fwrite(data,1,n,r261_iq_file) : fread(data,1,n,r261_iq_file);
  if (actual!=n) { fprintf(stderr,"R261 IQ short IO\n"); exit(3); }
  r261_iq_bytes+=n;
}
static uint64_t r261_svc_now(void) { struct timespec t; if (clock_gettime(CLOCK_MONOTONIC_RAW,&t)) return 0; return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec; }
__attribute__((destructor)) static void r261_service_flush(void) {
  if (r261_iq_file) { if (fclose(r261_iq_file)) fprintf(stderr,"R261 IQ close error\n"); r261_iq_file=NULL; }
  fprintf(stderr,"R261_IQ_BYTES=%llu\n",(unsigned long long)r261_iq_bytes);
  const char *p=getenv("R261_SERVICE_TRACE"); if (!p || !*p) return;
  FILE *f=fopen(p,"w"); if (!f) { perror("R261_SERVICE_TRACE"); return; }
  fprintf(f,"idx,frame,slot,trial,round,error,cpu_start,cpu_end,snr,input_fnv1a64,tx_fnv1a64,start,phy_start,end\n");
  for (unsigned i=0;i<r261_service_count;i++) { r261_service_row *r=&r261_service[i];
    fprintf(f,"%u,%d,%d,%d,%d,%d,%d,%d,%.3f,%llu,%llu,%llu,%llu,%llu\n",i,r->frame,r->slot,r->trial,r->round,r->error,r->cpu_start,r->cpu_end,r->snr,(unsigned long long)r->input_hash,(unsigned long long)r->tx_hash,(unsigned long long)r->start,(unsigned long long)r->phy_start,(unsigned long long)r->end);
  }
  fprintf(f,"# dropped=%u\n",r261_service_lost); fclose(f);
}
'''
ulsim = replace_one(ulsim, '#include <stdint.h>', '#include <stdint.h>\n#include <string.h>\n' + svc)
ulsim = replace_one(ulsim, '  for (i = 1; i < TBS/8; i++) {\n    ulsch_input_buffer[i] = (uint8_t)rand();\n  }', '  for (i = 1; i < TBS/8; i++) {\n    ulsch_input_buffer[i] = (uint8_t)rand();\n  }\n  r261_iq_exchange(ulsch_input_buffer, TBS/8);')
ulsim = replace_one(ulsim, '        nr_ofdm_demod_and_rx_rotation(rxdata,', '''        uint64_t r261_hash=14695981039346656037ull;
        uint64_t r261_tx_hash=14695981039346656037ull;
        const unsigned char *r261_tx=(const unsigned char *)UE->ul_harq_processes[harq_pid].f;
        for (size_t r261_k=0; r261_k<((size_t)available_bits+7)/8; r261_k++) { r261_tx_hash^=r261_tx[r261_k]; r261_tx_hash*=1099511628211ull; }
        for (int r261_a=0; r261_a<gNB->frame_parms.nb_antennas_rx; r261_a++) {
          r261_iq_exchange(&rxdata[r261_a][slot_offset],(size_t)slot_length*sizeof(c16_t));
          const unsigned char *r261_iq=(const unsigned char *)&rxdata[r261_a][slot_offset];
          for (size_t r261_k=0; r261_k<(size_t)slot_length*sizeof(c16_t); r261_k++) { r261_hash^=r261_iq[r261_k]; r261_hash*=1099511628211ull; }
        }
        unsigned r261_cpu_start=~0u, r261_cpu_end=~0u;
        if (syscall(SYS_getcpu,&r261_cpu_start,NULL,NULL)) r261_cpu_start=~0u;
        uint64_t r261_start = r261_svc_now();
        nr_ofdm_demod_and_rx_rotation(rxdata,''')
ulsim = replace_one(ulsim, '        ul_proc_error = phy_procedures_gNB_uespec_RX(gNB, frame, slot, &UL_INFO);', '''        uint64_t r261_phy_start = r261_svc_now();
        ul_proc_error = phy_procedures_gNB_uespec_RX(gNB, frame, slot, &UL_INFO);
        uint64_t r261_end = r261_svc_now();
        if (syscall(SYS_getcpu,&r261_cpu_end,NULL,NULL)) r261_cpu_end=~0u;
        if (r261_service_count < 65536) {
          r261_service[r261_service_count++] = (r261_service_row){frame,slot,trial,round,ul_proc_error,(int)r261_cpu_start,(int)r261_cpu_end,SNR,r261_hash,r261_tx_hash,r261_start,r261_phy_start,r261_end};
        } else r261_service_lost++;''')
(out/'ulsim.c').write_text(ulsim)
for p in (comp_path,aal_path,ulsim_path,header_path,llr_header_path,out/'nr_channel_compensation.c',out/'nrLDPC_coding_aal.c',out/'ulsim.c'):
    print(hashlib.sha256(p.read_bytes()).hexdigest(),p)
