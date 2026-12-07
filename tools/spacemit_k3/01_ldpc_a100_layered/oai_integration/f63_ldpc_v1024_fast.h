/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F63_LDPC_V1024_FAST_H
#define F63_LDPC_V1024_FAST_H
/*
 * Fixed-VLEN=1024 BG1 layered offset min-sum, precomputed plan.
 * This header is C11 and -march=rv64gc safe: it does not include riscv_vector.h.
 *
 * Strides are element counts, matching t5q_work.c / T6Z_LSTRIDE / T6Z_RSTRIDE:
 *   lstride = 2*z + T5Q_SENT_I16   (8 int16 sentinels; Z=384 -> 776)
 *   rstride = z + T5Q_SENT_I8      (16 int8 sentinels; Z=384 -> 400)
 * The live circular mirror is L[col*lstride + 0 .. 2*z). Sentinels sit after that.
 *
 * Status: written, not compiled (session machine must not build or run this).
 */
#include "t5q_dec.h"

#include <stddef.h>
#include <stdint.h>

enum {
  F63_LDPC_FAST_TILES = 3,
  F63_LDPC_FAST_VMAX = 128
};

_Static_assert(T5Q_ROW == 46, "BG1 rows");
_Static_assert(T5Q_COL == 68, "BG1 cols");
_Static_assert(T5Q_EDGES == 316, "BG1 edges");
_Static_assert(T5Q_MAX_DEG == 19, "BG1 max degree");
_Static_assert(T5Q_KB == 22, "BG1 Kb");
_Static_assert(T5Q_SENT_I16 == 8, "L sentinel elements");
_Static_assert(T5Q_SENT_I8 == 16, "R/q sentinel elements");
_Static_assert(2 * 384 + T5Q_SENT_I16 == 776, "T6Z_LSTRIDE(384)");
_Static_assert(384 + T5Q_SENT_I8 == 400, "T6Z_RSTRIDE(384)");

/* wrap_mode:
 *   0: shift+z0+vl <= z. Two full stores at +0 and +z.
 *   1: shift+z0 >= z. Two full stores at +0 and -z.
 *   2: window crosses z. nlo = z-(shift+z0); high lanes wrap to column offset 0.
 */
typedef struct f63_fast_tile {
  int32_t l_off_tile;
  int32_t r_off_tile;
  int16_t wrap_mode;
  int16_t nlo;
} f63_fast_tile;

typedef struct f63_fast_edge {
  int32_t l_off_s;
  int32_t r_off;
  uint16_t shift;
  uint16_t col;
  f63_fast_tile tile[F63_LDPC_FAST_TILES];
} f63_fast_edge;

typedef struct f63_fast_row {
  uint16_t edge0;
  uint8_t deg;
  uint8_t pad;
  f63_fast_edge e[T5Q_MAX_DEG];
} f63_fast_row;

typedef struct f63_ldpc_fast_plan {
  int z;
  int lstride;
  int rstride;
  int ntiles;
  int nedges;
  int z0[F63_LDPC_FAST_TILES];
  int vl[F63_LDPC_FAST_TILES];
  f63_fast_row row[T5Q_ROW];
} f63_ldpc_fast_plan;

/* 0 on success, -1 on bad arguments or an unexpected graph. *fp is incomplete on failure. */
int f63_ldpc_fast_plan_init(f63_ldpc_fast_plan *fp, const t5q_graph *g, int lstride, int rstride);

/* Vector entry points. Compile the defining TU with
 *   -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto
 * Returns 0, or -1 (arguments), -2 (vlenb != 128). export returns the byte count or -1/-2/-3.
 */
int f63_ldpc_v1024_fast_prepare_i8(const f63_ldpc_fast_plan *fp, t5q_work *w, const int8_t *llr);
int f63_ldpc_v1024_fast_kernel(const f63_ldpc_fast_plan *fp, t5q_work *w, int max_iters,
                               int early_stop, int *iters_used_out);
int f63_ldpc_v1024_fast_export_packed(const f63_ldpc_fast_plan *fp, const t5q_work *w, uint8_t *dst,
                                      size_t dst_cap, int k_bits, int f_bits);

/* 1 if every legacy check is satisfied, 0 if not, -1 on bad arguments, -2 if vlenb != 128.
 * Hard bit is 1 iff L < 0. legacy[] is a row permutation of standard[], so the
 * all-zero result matches t5q_syndrome's H*c^T == 0.
 */
int f63_ldpc_v1024_syndrome_ok(const f63_ldpc_fast_plan *fp, const t5q_work *w);

/* Same layout as f63_ldpc_ops in ../ldpc/f63_ldpc_abi.h. The tag matches that header. */
struct f63_ldpc_ops;

/* Non-early-stop plugin (bit-exact fixed iteration count) and early-stop plugin.
 * f63_v1024_fill_ops is the dlsym name used by f63_ldpc_core_bench / f63_ldpc_aal_bench.
 */
typedef int (*f63_oai_crc_fn)(uint8_t *decoded_bytes, uint32_t n_bits, uint8_t crc_type);

int f63_ldpc_v1024_deinterleave_rm(const int16_t *llr_f, int16_t *harq_e, int16_t *harq_d,
                                   uint32_t E, uint8_t Qm, uint32_t N, uint32_t Ncb,
                                   uint32_t k0, uint8_t clear, uint32_t F, uint32_t Foffset);

int f63_ldpc_v1024_decode_oai_cb(const f63_ldpc_fast_plan *fp, t5q_work *w,
                                 const int16_t *harq_d, int z, int kprime, int k, int kc,
                                 int max_iters, int early_stop,
                                 uint8_t *out_c, size_t out_cap, uint8_t crc_type,
                                 f63_oai_crc_fn crc_fn, int *crc_ok_out, int *iters_used_out);

int f63_v1024_fast_fill_ops(struct f63_ldpc_ops *ops);
int f63_v1024_fast_es_fill_ops(struct f63_ldpc_ops *ops);
int f63_v1024_fill_ops(struct f63_ldpc_ops *ops);

#endif
