#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
"""Patch copy of nrLDPC_coding_segment_decoder.c to add F63 O-RAN AAL-L1-FEC Pool & Scalar ref."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
dst = pathlib.Path(sys.argv[2])

# 1. Include f63_aal_fec_hook.inc right before nr_process_decode_segment
anchor1 = "static void nr_process_decode_segment(void *arg)"
hook_inc = """static __thread int f63_tls_no_tpool = 0;
#include "f63_aal_fec_hook.inc"

static int f63_try_scalar_ldpc(const t_nrLDPC_dec_params *p_dec, const int8_t *llr_i8,
                               int z, int k_bits, int f_bits, int kprime,
                               uint8_t *out_c, int *iters_out) {
  static pthread_once_t s_once = PTHREAD_ONCE_INIT;
  static int s_ok = 0;
  static t5q_graphs s_graphs;
  if (!getenv("F63_SCALAR_LDPC") || strcmp(getenv("F63_SCALAR_LDPC"), "1") != 0)
    return 0;
  if (s_ok == 0) {
    char err[256] = {0};
    if (t5q_graph_load("/opt/oai/k3_port/service_integration_candidate_f47_q1_01/data/5G_bg1.csv",
                       "/opt/oai/k3_port/service_integration_candidate_f47_q1_01/data/bg1_z384.h",
                       &s_graphs, err, sizeof(err)) == 0)
      s_ok = 1;
    else
      s_ok = -1;
  }
  (void)s_once;
  if (s_ok != 1 || p_dec->BG != 1)
    return 0;
  const t5q_graph *g = t5q_graph_by_z(&s_graphs, z);
  if (!g)
    return 0;
  int max_it = getenv("F63_SCALAR_ITERS") ? atoi(getenv("F63_SCALAR_ITERS")) : 1;
  int16_t *llr16 = (int16_t *)malloc((size_t)68 * (size_t)z * sizeof(int16_t));
  int16_t *out_l = (int16_t *)malloc((size_t)68 * (size_t)z * sizeof(int16_t));
  int8_t *out_r = (int8_t *)malloc((size_t)316 * (size_t)z);
  for (int i = 0; i < 68 * z; i++) llr16[i] = (int16_t)llr_i8[i];
  int rc = t5q_scalar_decode(g, llr16, max_it, out_l, out_r);
  int nbytes = (k_bits + 7) >> 3;
  int info = k_bits - f_bits;
  memset(out_c, 0, (size_t)nbytes);
  if (rc == 0) {
    for (int b = 0; b < info; b++) {
      int col = b / z, off = b % z;
      if (out_l[col * z + off] < 0)
        out_c[b >> 3] |= (uint8_t)(0x80u >> (b & 7));
    }
  }
  free(llr16); free(out_l); free(out_r);
  int crc_ok = (rc == 0 && check_crc(out_c, (uint32_t)kprime, p_dec->crc_type)) ? 1 : 0;
  *iters_out = crc_ok ? 1 : p_dec->numMaxIter;
  return 1;
}

static void nr_process_decode_segment(void *arg)"""
assert src.count(anchor1) == 1
src = src.replace(anchor1, hook_inc, 1)

# 2. Hook F63_SCALAR_LDPC inside nr_process_decode_segment right at #if defined(K3_T7R19_DISPATCH)
anchor2 = """#if defined(K3_T7R19_DISPATCH)
  int decodeIterations;
  const char *t7r19_path = "stock";
  const char *t7r19_reason = "f47_not_admitted";"""
repl2 = """#if defined(K3_T7R19_DISPATCH)
  int decodeIterations;
  const char *t7r19_path = "stock";
  const char *t7r19_reason = "f47_not_admitted";
  if (f63_try_scalar_ldpc(p_decoderParms, l, rdata->Z, K, rdata->F, p_decoderParms->Kprime,
                          (uint8_t *)llrProcBuf, &decodeIterations)) {
    t7r19_path = "f63_scalar";
    t7r19_reason = "scalar_ref";
  } else"""
assert src.count(anchor2) == 1
src = src.replace(anchor2, repl2, 1)

# 3. Skip pushTpool when f63_tls_no_tpool == 1
anchor3 = """    task_t t = {.func = &nr_process_decode_segment, .args = rdata};
    pushTpool(nrLDPC_slot_decoding_parameters->threadPool, t);"""
repl3 = """    if (!f63_tls_no_tpool) {
      task_t t = {.func = &nr_process_decode_segment, .args = rdata};
      pushTpool(nrLDPC_slot_decoding_parameters->threadPool, t);
    }"""
assert src.count(anchor3) == 1
src = src.replace(anchor3, repl3, 1)

# 4. In nrLDPC_coding_decoder, run f63_aal_fec_run_slot when active
anchor4 = """  for (int pusch_id = 0; pusch_id < nrLDPC_slot_decoding_parameters->nb_TBs; pusch_id++) {
    (void)nrLDPC_prepare_TB_decoding(nrLDPC_slot_decoding_parameters, pusch_id, &t_info);
  }
  f41_tls_binds = NULL;
  f41_tls_ntb = 0;

  // Execute thread pool tasks
  join_task_ans(t_info.ans);"""

repl4 = """  int use_f63_aal = f63_aal_fec_active(nrLDPC_slot_decoding_parameters);
  f63_tls_no_tpool = use_f63_aal;
  for (int pusch_id = 0; pusch_id < nrLDPC_slot_decoding_parameters->nb_TBs; pusch_id++) {
    (void)nrLDPC_prepare_TB_decoding(nrLDPC_slot_decoding_parameters, pusch_id, &t_info);
  }
  f63_tls_no_tpool = 0;
  f41_tls_binds = NULL;
  f41_tls_ntb = 0;

  if (use_f63_aal) {
    f63_aal_fec_run_slot(arr, (int)t_info.len);
  } else {
    // Execute thread pool tasks
    join_task_ans(t_info.ans);
  }"""
assert src.count(anchor4) == 1
src = src.replace(anchor4, repl4, 1)

dst.write_text(src, encoding="utf-8", newline="\n")
print("Wrote", dst)
