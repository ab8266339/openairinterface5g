/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "f63_ldpc_v1024_fast.h"

#include <riscv_vector.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if !defined(__riscv_v_fixed_vlen) || __riscv_v_fixed_vlen != 1024
#error "f63_ldpc_v1024_fast.c requires -mrvv-vector-bits=zvl with VLEN 1024"
#endif
_Static_assert(__riscv_v_fixed_vlen == 1024, "fixed VLEN must be 1024");

/* Compile:
 *   -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto
 * Link with f63_ldpc_v1024_fast_plan.c built -O2 -march=rv64gc -fno-lto.
 * Written, not compiled on the session machine.
 */
const char f63_ldpc_v1024_fast_marker[] __attribute__((used)) = "F63_LDPC_V1024_FAST";

static int f63_vlen_ok(void) {
  size_t v;
  __asm__ volatile("csrr %0, 0xc22" : "=r"(v));
  return v == 128u;
}

static int f63_plan_matches(const f63_ldpc_fast_plan *fp, const t5q_work *w) {
  int sum;
  int t;
  if (!fp || !w || !w->L || !w->R)
    return 0;
  if (w->z != fp->z || w->lstride != fp->lstride || w->rstride != fp->rstride)
    return 0;
  if (fp->z != 224 && fp->z != 288 && fp->z != 352 && fp->z != 384)
    return 0;
  if (fp->ntiles < 2 || fp->ntiles > F63_LDPC_FAST_TILES)
    return 0;
  if (fp->nedges != T5Q_EDGES || fp->z0[0] != 0 || fp->vl[0] != F63_LDPC_FAST_VMAX)
    return 0;
  sum = 0;
  for (t = 0; t < fp->ntiles; t++) {
    if (fp->vl[t] <= 0 || fp->vl[t] > F63_LDPC_FAST_VMAX)
      return 0;
    sum += fp->vl[t];
  }
  return sum == fp->z;
}

static inline __attribute__((always_inline)) vint8m1_t f63_abs8(vint8m1_t v, size_t vl) {
  return __riscv_vmax_vv_i8m1(v, __riscv_vneg_v_i8m1(v, vl), vl);
}

static inline __attribute__((always_inline)) vint8m1_t f63_xor8(vint8m1_t a, vint8m1_t b,
                                                                size_t vl) {
  return __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vxor_vv_u8m1(
      __riscv_vreinterpret_v_i8m1_u8m1(a), __riscv_vreinterpret_v_i8m1_u8m1(b), vl));
}

/* Bit-exact with t5q_store_pair. l_off_s - shift is the column base. */
static inline __attribute__((always_inline)) void f63_store_l(int16_t *restrict L,
                                                              const f63_fast_edge *fe,
                                                              const f63_fast_tile *tl, int z,
                                                              vint16m2_t neu, size_t vl) {
  int16_t *at = L + tl->l_off_tile;
  if (tl->wrap_mode == 0) {
    __riscv_vse16_v_i16m2(at, neu, vl);
    __riscv_vse16_v_i16m2(at + z, neu, vl);
  } else if (tl->wrap_mode == 1) {
    __riscv_vse16_v_i16m2(at, neu, vl);
    __riscv_vse16_v_i16m2(at - z, neu, vl);
  } else {
    size_t nlo = (size_t)tl->nlo;
    size_t nhi = vl - nlo;
    vint16m2_t hi = __riscv_vslidedown_vx_i16m2(neu, nlo, vl);
    int16_t *base = L + (fe->l_off_s - (int)fe->shift);
    __riscv_vse16_v_i16m2(at, neu, nlo);
    __riscv_vse16_v_i16m2(at + z, neu, nlo);
    __riscv_vse16_v_i16m2(base, hi, nhi);
    __riscv_vse16_v_i16m2(base + z, hi, nhi);
  }
}

#define F63_PASS1(qv, idx)                                                                         \
  do {                                                                                             \
    const f63_fast_edge *fe_ = &row->e[(idx)];                                                     \
    const f63_fast_tile *tl_ = &fe_->tile[ti];                                                     \
    vint16m2_t lv_ = __riscv_vle16_v_i16m2(L + tl_->l_off_tile, vl);                               \
    vint8m1_t rv_ = __riscv_vle8_v_i8m1(R + tl_->r_off_tile, vl);                                  \
    vint16m2_t sd_ =                                                                               \
        __riscv_vssub_vv_i16m2(lv_, __riscv_vsext_vf2_i16m2(rv_, vl), vl);                         \
    vint8m1_t a_;                                                                                  \
    vint8m1_t old_;                                                                                \
    sd_ = __riscv_vmax_vx_i16m2(sd_, -127, vl);                                                    \
    sd_ = __riscv_vmin_vx_i16m2(sd_, 127, vl);                                                     \
    (qv) = __riscv_vncvt_x_x_w_i8m1(sd_, vl);                                                      \
    a_ = f63_abs8((qv), vl);                                                                       \
    old_ = min1;                                                                                   \
    sgn = f63_xor8(sgn, (qv), vl);                                                                 \
    min1 = __riscv_vmin_vv_i8m1(min1, a_, vl);                                                     \
    min2 = __riscv_vmin_vv_i8m1(min2, __riscv_vmax_vv_i8m1(old_, a_, vl), vl);                     \
  } while (0)

#define F63_PASS2(qv, idx)                                                                         \
  do {                                                                                             \
    const f63_fast_edge *fe_ = &row->e[(idx)];                                                     \
    const f63_fast_tile *tl_ = &fe_->tile[ti];                                                     \
    vint8m1_t a_ = f63_abs8((qv), vl);                                                             \
    vint8m1_t mex_ = __riscv_vmerge_vvm_i8m1(                                                      \
        min1, min2, __riscv_vmseq_vv_i8m1_b8(a_, min1, vl), vl);                                   \
    vint16m2_t wide_ =                                                                             \
        __riscv_vmul_vx_i16m2(__riscv_vsext_vf2_i16m2(mex_, vl), 3, vl);                           \
    vint8m1_t mag_;                                                                                \
    vint8m1_t rnew_;                                                                               \
    vint8m1_t rold_;                                                                               \
    vint16m2_t lv_;                                                                                \
    wide_ = __riscv_vreinterpret_v_u16m2_i16m2(                                                    \
        __riscv_vsrl_vx_u16m2(__riscv_vreinterpret_v_i16m2_u16m2(wide_), 2, vl));                  \
    mag_ = __riscv_vncvt_x_x_w_i8m1(wide_, vl);                                                    \
    rnew_ = __riscv_vmerge_vvm_i8m1(                                                               \
        mag_, __riscv_vneg_v_i8m1(mag_, vl),                                                       \
        __riscv_vmslt_vx_i8m1_b8(f63_xor8(sgn, (qv), vl), 0, vl), vl);                             \
    lv_ = __riscv_vle16_v_i16m2(L + tl_->l_off_tile, vl);                                          \
    rold_ = __riscv_vle8_v_i8m1(R + tl_->r_off_tile, vl);                                          \
    lv_ = __riscv_vsadd_vv_i16m2(                                                                  \
        lv_,                                                                                       \
        __riscv_vsub_vv_i16m2(__riscv_vsext_vf2_i16m2(rnew_, vl),                                  \
                              __riscv_vsext_vf2_i16m2(rold_, vl), vl),                             \
        vl);                                                                                       \
    __riscv_vse8_v_i8m1(R + tl_->r_off_tile, rnew_, vl);                                           \
    f63_store_l(L, fe_, tl_, z, lv_, vl);                                                          \
  } while (0)

/* q0.. stay named locals so GCC keeps them in vregs. The comma after `body` splits VA_ARGS. */
#define F63_DEF_CHUNK(name, body, ...)                                                             \
  static inline __attribute__((always_inline)) void name(                                         \
      const f63_fast_row *row, int ti, int16_t *restrict L, int8_t *restrict R, int z,             \
      size_t vl) {                                                                                 \
    vint8m1_t __VA_ARGS__;                                                                         \
    vint8m1_t min1 = __riscv_vmv_v_x_i8m1(127, vl);                                                \
    vint8m1_t min2 = __riscv_vmv_v_x_i8m1(127, vl);                                                \
    vint8m1_t sgn = __riscv_vmv_v_x_i8m1(0, vl);                                                   \
    body                                                                                           \
  }

F63_DEF_CHUNK(f63_chunk3,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);,
              q0, q1, q2)

F63_DEF_CHUNK(f63_chunk4,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);,
              q0, q1, q2, q3)

F63_DEF_CHUNK(f63_chunk5,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS1(q4, 4);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);
              F63_PASS2(q4, 4);,
              q0, q1, q2, q3, q4)

F63_DEF_CHUNK(f63_chunk6,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS1(q4, 4);
              F63_PASS1(q5, 5);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);
              F63_PASS2(q4, 4);
              F63_PASS2(q5, 5);,
              q0, q1, q2, q3, q4, q5)

F63_DEF_CHUNK(f63_chunk7,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS1(q4, 4);
              F63_PASS1(q5, 5);
              F63_PASS1(q6, 6);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);
              F63_PASS2(q4, 4);
              F63_PASS2(q5, 5);
              F63_PASS2(q6, 6);,
              q0, q1, q2, q3, q4, q5, q6)

F63_DEF_CHUNK(f63_chunk8,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS1(q4, 4);
              F63_PASS1(q5, 5);
              F63_PASS1(q6, 6);
              F63_PASS1(q7, 7);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);
              F63_PASS2(q4, 4);
              F63_PASS2(q5, 5);
              F63_PASS2(q6, 6);
              F63_PASS2(q7, 7);,
              q0, q1, q2, q3, q4, q5, q6, q7)

F63_DEF_CHUNK(f63_chunk9,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS1(q4, 4);
              F63_PASS1(q5, 5);
              F63_PASS1(q6, 6);
              F63_PASS1(q7, 7);
              F63_PASS1(q8, 8);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);
              F63_PASS2(q4, 4);
              F63_PASS2(q5, 5);
              F63_PASS2(q6, 6);
              F63_PASS2(q7, 7);
              F63_PASS2(q8, 8);,
              q0, q1, q2, q3, q4, q5, q6, q7, q8)

F63_DEF_CHUNK(f63_chunk10,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS1(q4, 4);
              F63_PASS1(q5, 5);
              F63_PASS1(q6, 6);
              F63_PASS1(q7, 7);
              F63_PASS1(q8, 8);
              F63_PASS1(q9, 9);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);
              F63_PASS2(q4, 4);
              F63_PASS2(q5, 5);
              F63_PASS2(q6, 6);
              F63_PASS2(q7, 7);
              F63_PASS2(q8, 8);
              F63_PASS2(q9, 9);,
              q0, q1, q2, q3, q4, q5, q6, q7, q8, q9)

F63_DEF_CHUNK(f63_chunk19,
              F63_PASS1(q0, 0);
              F63_PASS1(q1, 1);
              F63_PASS1(q2, 2);
              F63_PASS1(q3, 3);
              F63_PASS1(q4, 4);
              F63_PASS1(q5, 5);
              F63_PASS1(q6, 6);
              F63_PASS1(q7, 7);
              F63_PASS1(q8, 8);
              F63_PASS1(q9, 9);
              F63_PASS1(q10, 10);
              F63_PASS1(q11, 11);
              F63_PASS1(q12, 12);
              F63_PASS1(q13, 13);
              F63_PASS1(q14, 14);
              F63_PASS1(q15, 15);
              F63_PASS1(q16, 16);
              F63_PASS1(q17, 17);
              F63_PASS1(q18, 18);
              F63_PASS2(q0, 0);
              F63_PASS2(q1, 1);
              F63_PASS2(q2, 2);
              F63_PASS2(q3, 3);
              F63_PASS2(q4, 4);
              F63_PASS2(q5, 5);
              F63_PASS2(q6, 6);
              F63_PASS2(q7, 7);
              F63_PASS2(q8, 8);
              F63_PASS2(q9, 9);
              F63_PASS2(q10, 10);
              F63_PASS2(q11, 11);
              F63_PASS2(q12, 12);
              F63_PASS2(q13, 13);
              F63_PASS2(q14, 14);
              F63_PASS2(q15, 15);
              F63_PASS2(q16, 16);
              F63_PASS2(q17, 17);
              F63_PASS2(q18, 18);,
              q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, q16, q17, q18)

/* Degrees other than 3..10 and 19. q lives in this array, not in w->q. */
static inline __attribute__((always_inline)) void
f63_chunk_fallback(const f63_fast_row *row, int ti, int16_t *restrict L, int8_t *restrict R, int z,
                   size_t vl) {
  int8_t qbuf[T5Q_MAX_DEG][128] __attribute__((aligned(64)));
  vint8m1_t min1 = __riscv_vmv_v_x_i8m1(127, vl);
  vint8m1_t min2 = __riscv_vmv_v_x_i8m1(127, vl);
  vint8m1_t sgn = __riscv_vmv_v_x_i8m1(0, vl);
  int deg = (int)row->deg;
  int e;
  for (e = 0; e < deg; e++) {
    vint8m1_t qe;
    F63_PASS1(qe, e);
    __riscv_vse8_v_i8m1(qbuf[e], qe, vl);
  }
  for (e = 0; e < deg; e++) {
    vint8m1_t qe = __riscv_vle8_v_i8m1(qbuf[e], vl);
    F63_PASS2(qe, e);
  }
}

#define F63_TILES(fn)                                                                              \
  do {                                                                                             \
    fn(row, 0, L, R, z, (size_t)vl0);                                                              \
    if (ntiles > 1)                                                                                \
      fn(row, 1, L, R, z, (size_t)vl1);                                                            \
    if (ntiles > 2)                                                                                \
      fn(row, 2, L, R, z, (size_t)vl2);                                                            \
  } while (0)

static inline __attribute__((always_inline)) int
f63_rows_once(const f63_ldpc_fast_plan *fp, int16_t *restrict L, int8_t *restrict R) {
  const int z = fp->z;
  const int ntiles = fp->ntiles;
  const int vl0 = fp->vl[0];
  const int vl1 = fp->vl[1];
  const int vl2 = fp->vl[2];
  int r;
  for (r = 0; r < T5Q_ROW; r++) {
    const f63_fast_row *row = &fp->row[r];
    int deg = (int)row->deg;
    switch (deg) {
    case 3:
      F63_TILES(f63_chunk3);
      break;
    case 4:
      F63_TILES(f63_chunk4);
      break;
    case 5:
      F63_TILES(f63_chunk5);
      break;
    case 6:
      F63_TILES(f63_chunk6);
      break;
    case 7:
      F63_TILES(f63_chunk7);
      break;
    case 8:
      F63_TILES(f63_chunk8);
      break;
    case 9:
      F63_TILES(f63_chunk9);
      break;
    case 10:
      F63_TILES(f63_chunk10);
      break;
    case 19:
      F63_TILES(f63_chunk19);
      break;
    default:
      if (deg < 2 || deg > T5Q_MAX_DEG)
        return -1;
      F63_TILES(f63_chunk_fallback);
      break;
    }
  }
  return 0;
}

static inline __attribute__((always_inline)) int f63_syndrome_fast(const f63_ldpc_fast_plan *fp,
                                                                     const int16_t *L) {
  int r;
  int t;
  for (r = 0; r < T5Q_ROW; r++) {
    const f63_fast_row *row = &fp->row[r];
    int deg = (int)row->deg;
    if (deg < 2)
      return 0;
    for (t = 0; t < fp->ntiles; t++) {
      size_t vl = (size_t)fp->vl[t];
      vbool8_t syn;
      int e;
      if (vl == 0)
        continue;
      syn = __riscv_vmslt_vx_i16m2_b8(
          __riscv_vle16_v_i16m2(L + row->e[0].tile[t].l_off_tile, vl), 0, vl);
      for (e = 1; e < deg; e++) {
        vint16m2_t lv = __riscv_vle16_v_i16m2(L + row->e[e].tile[t].l_off_tile, vl);
        syn = __riscv_vmxor_mm_b8(syn, __riscv_vmslt_vx_i16m2_b8(lv, 0, vl), vl);
      }
      if (__riscv_vfirst_m_b8(syn, vl) >= 0)
        return 0;
    }
  }
  return 1;
}

int f63_ldpc_v1024_syndrome_ok(const f63_ldpc_fast_plan *fp, const t5q_work *w) {
  if (!f63_vlen_ok())
    return -2;
  if (!f63_plan_matches(fp, w))
    return -1;
  return f63_syndrome_fast(fp, w->L);
}

int f63_ldpc_v1024_fast_prepare_i8(const f63_ldpc_fast_plan *fp, t5q_work *w, const int8_t *llr) {
  int16_t *L;
  int8_t *R;
  int col;
  int e;
  int t;
  int z;
  int ntiles;
  vint8m1_t zero8;
  if (!f63_vlen_ok())
    return -2;
  if (!f63_plan_matches(fp, w) || !llr)
    return -1;
  L = w->L;
  R = w->R;
  z = fp->z;
  ntiles = fp->ntiles;
  zero8 = __riscv_vmv_v_x_i8m1(0, (size_t)F63_LDPC_FAST_VMAX);
  for (e = 0; e < fp->nedges; e++) {
    int8_t *rp = R + (size_t)e * (size_t)fp->rstride;
    for (t = 0; t < ntiles; t++)
      __riscv_vse8_v_i8m1(rp + fp->z0[t], zero8, (size_t)fp->vl[t]);
  }
  for (col = 0; col < T5Q_COL; col++) {
    int16_t *dst = L + (size_t)col * (size_t)fp->lstride;
    const int8_t *src = llr + (size_t)col * (size_t)z;
    for (t = 0; t < ntiles; t++) {
      size_t vl = (size_t)fp->vl[t];
      vint8m1_t v = __riscv_vle8_v_i8m1(src + fp->z0[t], vl);
      vint16m2_t w16 = __riscv_vsext_vf2_i16m2(v, vl);
      __riscv_vse16_v_i16m2(dst + fp->z0[t], w16, vl);
      __riscv_vse16_v_i16m2(dst + z + fp->z0[t], w16, vl);
    }
  }
  return 0;
}

int f63_ldpc_v1024_fast_kernel(const f63_ldpc_fast_plan *fp, t5q_work *w, int max_iters,
                               int early_stop, int *iters_used_out) {
  int it;
  if (!f63_vlen_ok())
    return -2;
  if (!f63_plan_matches(fp, w) || max_iters < 1 || max_iters > 20)
    return -1;
  for (it = 0; it < max_iters; it++) {
    int rc = f63_rows_once(fp, w->L, w->R);
    if (rc)
      return rc;
    if (early_stop) {
      int syn = f63_syndrome_fast(fp, w->L);
      if (syn == 1) {
        if (iters_used_out)
          *iters_used_out = it + 1;
        return 0;
      }
    }
  }
  if (iters_used_out)
    *iters_used_out = max_iters;
  return 0;
}

int f63_ldpc_v1024_fast_export_packed(const f63_ldpc_fast_plan *fp, const t5q_work *w, uint8_t *dst,
                                      size_t dst_cap, int k_bits, int f_bits) {
  int z;
  int nbytes;
  int info;
  int bits_left;
  int col;
  if (!f63_vlen_ok())
    return -2;
  if (!f63_plan_matches(fp, w) || !dst)
    return -1;
  z = fp->z;
  if ((z & 31) != 0 || k_bits <= 0 || f_bits < 0 || f_bits > k_bits || k_bits > T5Q_KB * z)
    return -1;
  nbytes = (k_bits + 7) >> 3;
  if (dst_cap < (size_t)nbytes)
    return -3;
  info = k_bits - f_bits;
  memset(dst, 0, (size_t)nbytes);
  bits_left = info;
  for (col = 0; col < T5Q_KB && bits_left > 0; col++) {
    int col_bits = bits_left < z ? bits_left : z;
    const int16_t *colp = w->L + (size_t)col * (size_t)fp->lstride;
    uint8_t *out = dst + (size_t)col * (size_t)(z >> 3);
    int produced = 0;
    int t;
    for (t = 0; t < fp->ntiles && produced < col_bits; t++) {
      int use = col_bits - produced;
      size_t vl;
      size_t nb;
      size_t off;
      vint16m2_t lv;
      vbool8_t neg;
      vuint8m1_t mb;
      uint8_t raw[16] __attribute__((aligned(16)));
      if (use > fp->vl[t])
        use = fp->vl[t];
      vl = (size_t)use;
      nb = (vl + 7u) >> 3;
      off = (size_t)(fp->z0[t] >> 3);
      if ((size_t)col * (size_t)(z >> 3) + off + nb > (size_t)nbytes)
        return -1;
      lv = __riscv_vle16_v_i16m2(colp + fp->z0[t], vl);
      neg = __riscv_vmslt_vx_i16m2_b8(lv, 0, vl);
      __riscv_vsm_v_b8(raw, neg, vl);
      mb = __riscv_vle8_v_u8m1(raw, nb);
      mb = __riscv_vbrev8_v_u8m1(mb, nb);
      __riscv_vse8_v_u8m1(out + off, mb, nb);
      produced += use;
    }
    if (produced != col_bits)
      return -1;
    bits_left -= col_bits;
  }
  if (bits_left != 0)
    return -1;
  if ((info & 7) != 0)
    dst[info >> 3] &= (uint8_t)(0xFFu << (8 - (info & 7)));
  return nbytes;
}

/* Layout matches f63_ldpc_ops in ../ldpc/f63_ldpc_abi.h. The f41 plan pointer is unused. */
typedef struct t5q_native_plan_f41 t5q_native_plan_f41;

struct f63_ldpc_ops {
  int (*prepare_i8)(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w,
                    const int8_t *llr, size_t llr_count);
  int (*kernel)(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w, int iters);
  int (*export_packed)(const t5q_graph *g, const t5q_native_plan_f41 *plan, const t5q_work *w,
                       uint8_t *dst, size_t dst_cap, int k_bits, int f_bits);
  int (*mirrors_ok)(const t5q_work *w);
  int (*sentinels_ok)(const t5q_work *w);
};

static f63_ldpc_fast_plan g_fast_plan;
static const t5q_graph *g_fast_graph;
static atomic_int g_fast_state;

static const f63_ldpc_fast_plan *f63_fast_bind(const t5q_graph *g, const t5q_work *w) {
  int st;
  if (!g || !w || w->z != g->z)
    return NULL;
  st = atomic_load_explicit(&g_fast_state, memory_order_acquire);
  if (st == 2) {
    if (g_fast_graph == g && g_fast_plan.z == g->z && g_fast_plan.lstride == w->lstride &&
        g_fast_plan.rstride == w->rstride)
      return &g_fast_plan;
    return NULL;
  }
  if (st == 0) {
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_fast_state, &expected, 1, memory_order_acq_rel,
                                                memory_order_acquire)) {
      if (f63_ldpc_fast_plan_init(&g_fast_plan, g, w->lstride, w->rstride) != 0) {
        atomic_store_explicit(&g_fast_state, 0, memory_order_release);
        return NULL;
      }
      g_fast_graph = g;
      atomic_store_explicit(&g_fast_state, 2, memory_order_release);
      return &g_fast_plan;
    }
  }
  for (;;) {
    st = atomic_load_explicit(&g_fast_state, memory_order_acquire);
    if (st == 2) {
      if (g_fast_graph == g && g_fast_plan.lstride == w->lstride &&
          g_fast_plan.rstride == w->rstride)
        return &g_fast_plan;
      return NULL;
    }
    if (st == 0)
      return NULL;
  }
}

static int f63_adapt_prepare(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w,
                             const int8_t *llr, size_t llr_count) {
  const f63_ldpc_fast_plan *fp;
  (void)plan;
  if (!g || !w || !llr || w->z != g->z || llr_count != (size_t)T5Q_COL * (size_t)g->z)
    return -1;
  fp = f63_fast_bind(g, w);
  if (!fp)
    return -1;
  return f63_ldpc_v1024_fast_prepare_i8(fp, w, llr);
}

static int f63_adapt_kernel_mode(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w,
                                 int iters, int early_stop) {
  const f63_ldpc_fast_plan *fp;
  int used = 0;
  (void)plan;
  if (!g || !w || w->z != g->z)
    return -1;
  fp = f63_fast_bind(g, w);
  if (!fp)
    return -1;
  return f63_ldpc_v1024_fast_kernel(fp, w, iters, early_stop, &used);
}

static int f63_adapt_kernel(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w,
                            int iters) {
  return f63_adapt_kernel_mode(g, plan, w, iters, 0);
}

static int f63_adapt_kernel_es(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w,
                               int iters) {
  return f63_adapt_kernel_mode(g, plan, w, iters, 1);
}

static int f63_adapt_export(const t5q_graph *g, const t5q_native_plan_f41 *plan, const t5q_work *w,
                            uint8_t *dst, size_t dst_cap, int k_bits, int f_bits) {
  const f63_ldpc_fast_plan *fp;
  (void)plan;
  if (!g || !w || w->z != g->z)
    return -1;
  fp = f63_fast_bind(g, w);
  if (!fp)
    return -1;
  return f63_ldpc_v1024_fast_export_packed(fp, w, dst, dst_cap, k_bits, f_bits);
}

static int f63_adapt_mirrors(const t5q_work *w) {
  int col;
  int z0;
  if (!w || !w->L || w->z <= 0)
    return -5;
  for (col = 0; col < T5Q_COL; col++) {
    const int16_t *p = w->L + (size_t)col * (size_t)w->lstride;
    for (z0 = 0; z0 < w->z; z0++) {
      if (p[z0] != p[w->z + z0])
        return -5;
    }
  }
  return 0;
}

static int f63_adapt_sentinels(const t5q_work *w) {
  int col;
  int e;
  int s;
  if (!w || !w->L || !w->R || !w->q)
    return -4;
  for (col = 0; col < T5Q_COL; col++) {
    for (s = 0; s < T5Q_SENT_I16; s++) {
      int16_t v = w->L[(size_t)col * (size_t)w->lstride + (size_t)(2 * w->z + s)];
      if (v != (int16_t)0x5A5A)
        return -4;
    }
  }
  for (e = 0; e < T5Q_EDGES; e++) {
    for (s = 0; s < T5Q_SENT_I8; s++) {
      if (w->R[(size_t)e * (size_t)w->rstride + (size_t)w->z + (size_t)s] != (int8_t)0x5A)
        return -4;
    }
  }
  for (e = 0; e < T5Q_MAX_DEG; e++) {
    for (s = 0; s < T5Q_SENT_I8; s++) {
      if (w->q[(size_t)e * (size_t)w->qstride + (size_t)w->z + (size_t)s] != (int8_t)0x5A)
        return -4;
    }
  }
  return 0;
}

static int f63_fill_ops(struct f63_ldpc_ops *ops, int early_stop) {
  if (!ops)
    return -1;
  ops->prepare_i8 = f63_adapt_prepare;
  ops->kernel = early_stop ? f63_adapt_kernel_es : f63_adapt_kernel;
  ops->export_packed = f63_adapt_export;
  ops->mirrors_ok = f63_adapt_mirrors;
  ops->sentinels_ok = f63_adapt_sentinels;
  return 0;
}

static void f63_rm_span_add(int16_t *dst, const int16_t *src, uint32_t len) {
  uint32_t p = 0;
  while (p < len) {
    size_t vl = __riscv_vsetvl_e16m4((size_t)(len - p));
    vint16m4_t vd = __riscv_vle16_v_i16m4(dst + p, vl);
    vint16m4_t vs = __riscv_vle16_v_i16m4(src + p, vl);
    __riscv_vse16_v_i16m4(dst + p, __riscv_vsadd_vv_i16m4(vd, vs, vl), vl);
    p += (uint32_t)vl;
  }
}

int f63_ldpc_v1024_deinterleave_rm(const int16_t *llr_f, int16_t *harq_e, int16_t *harq_d,
                                   uint32_t E, uint8_t Qm, uint32_t N, uint32_t Ncb,
                                   uint32_t k0, uint8_t clear, uint32_t F, uint32_t Foffset) {
  uint32_t eqm;
  uint32_t ind, k;
  if (!f63_vlen_ok())
    return -2;
  if (!llr_f || !harq_e || !harq_d || E == 0 || Qm == 0 || (E % Qm) != 0)
    return -1;
  if (Foffset > Ncb || F > Ncb - Foffset || F == Ncb)
    return -1;

  eqm = E / Qm;
  if (Qm == 1) {
    memcpy(harq_e, llr_f, (size_t)E * sizeof(int16_t));
  } else if (Qm == 2 && (((uintptr_t)llr_f & 3u) == 0)) {
    int16_t *e0 = harq_e;
    int16_t *e1 = harq_e + eqm;
    uint32_t i = 0;
    while (i < eqm) {
      size_t vl = __riscv_vsetvl_e32m4((size_t)(eqm - i));
      vuint32m4_t u = __riscv_vle32_v_u32m4((const uint32_t *)(llr_f + 2u * i), vl);
      vuint16m2_t u0 = __riscv_vncvt_x_x_w_u16m2(u, vl);
      vuint16m2_t u1 = __riscv_vnsrl_wx_u16m2(u, 16, vl);
      __riscv_vse16_v_i16m2(e0 + i, __riscv_vreinterpret_v_u16m2_i16m2(u0), vl);
      __riscv_vse16_v_i16m2(e1 + i, __riscv_vreinterpret_v_u16m2_i16m2(u1), vl);
      i += (uint32_t)vl;
    }
  } else if (Qm == 4 && (((uintptr_t)llr_f & 7u) == 0)) {
    int16_t *e0 = harq_e;
    int16_t *e1 = e0 + eqm;
    int16_t *e2 = e1 + eqm;
    int16_t *e3 = e2 + eqm;
    uint32_t i = 0;
    while (i < eqm) {
      size_t vl = __riscv_vsetvl_e64m4((size_t)(eqm - i));
      vuint64m4_t u = __riscv_vle64_v_u64m4((const uint64_t *)(llr_f + 4u * i), vl);
      vuint32m2_t lo = __riscv_vncvt_x_x_w_u32m2(u, vl);
      vuint32m2_t hi = __riscv_vnsrl_wx_u32m2(u, 32, vl);
      __riscv_vse16_v_i16m1(e0 + i, __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vncvt_x_x_w_u16m1(lo, vl)), vl);
      __riscv_vse16_v_i16m1(e1 + i, __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vnsrl_wx_u16m1(lo, 16, vl)), vl);
      __riscv_vse16_v_i16m1(e2 + i, __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vncvt_x_x_w_u16m1(hi, vl)), vl);
      __riscv_vse16_v_i16m1(e3 + i, __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vnsrl_wx_u16m1(hi, 16, vl)), vl);
      i += (uint32_t)vl;
    }
  } else {
    ptrdiff_t bstride = (ptrdiff_t)Qm * (ptrdiff_t)sizeof(int16_t);
    uint32_t c;
    for (c = 0; c < Qm; c++) {
      int16_t *ec = harq_e + c * eqm;
      const int16_t *fc = llr_f + c;
      uint32_t i = 0;
      while (i < eqm) {
        size_t vl = __riscv_vsetvl_e16m2((size_t)(eqm - i));
        vint16m2_t v = __riscv_vlse16_v_i16m2(fc + i * Qm, bstride, vl);
        __riscv_vse16_v_i16m2(ec + i, v, vl);
        i += (uint32_t)vl;
      }
    }
  }

  if (clear == 1) {
    vint16m4_t z0 = __riscv_vmv_v_x_i16m4(0, 256);
    uint32_t i = 0;
    while (i < N) {
      size_t vl = __riscv_vsetvl_e16m4((size_t)(N - i));
      __riscv_vse16_v_i16m4(harq_d + i, z0, vl);
      i += (uint32_t)vl;
    }
  }

  ind = k0;
  k = 0;
  if (ind < Foffset && k < E) {
    uint32_t cnt = (Foffset - ind < E - k) ? (Foffset - ind) : (E - k);
    f63_rm_span_add(harq_d + ind, harq_e + k, cnt);
    ind += cnt;
    k += cnt;
  }
  if (ind >= Foffset && ind < Foffset + F)
    ind = Foffset + F;
  if (ind < Ncb && k < E) {
    uint32_t cnt = (Ncb - ind < E - k) ? (Ncb - ind) : (E - k);
    f63_rm_span_add(harq_d + ind, harq_e + k, cnt);
    ind += cnt;
    k += cnt;
  }
  while (k < E) {
    ind = 0;
    if (Foffset > 0 && k < E) {
      uint32_t cnt = (Foffset < E - k) ? Foffset : (E - k);
      f63_rm_span_add(harq_d + ind, harq_e + k, cnt);
      ind += cnt;
      k += cnt;
    }
    ind = Foffset + F;
    if (ind < Ncb && k < E) {
      uint32_t cnt = (Ncb - ind < E - k) ? (Ncb - ind) : (E - k);
      f63_rm_span_add(harq_d + ind, harq_e + k, cnt);
      ind += cnt;
      k += cnt;
    }
  }
  return 0;
}

static void clamp_i16_to_i8_span(const int16_t *src, int8_t *dst, int n) {
  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
    vint16m2_t v = __riscv_vle16_v_i16m2(src + i, vl);
    v = __riscv_vmax_vx_i16m2(v, -128, vl);
    v = __riscv_vmin_vx_i16m2(v, 127, vl);
    __riscv_vse8_v_i8m1(dst + i, __riscv_vncvt_x_x_w_i8m1(v, vl), vl);
    i += (int)vl;
  }
}

static void fill_i8_span(int8_t *dst, int8_t val, int n) {
  int i = 0;
  vint8m1_t v = __riscv_vmv_v_x_i8m1(val, 128);
  while (i < n) {
    size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
    __riscv_vse8_v_i8m1(dst + i, v, vl);
    i += (int)vl;
  }
}

int f63_ldpc_v1024_decode_oai_cb(const f63_ldpc_fast_plan *fp, t5q_work *w,
                                 const int16_t *harq_d, int z, int kprime, int k, int kc,
                                 int max_iters, int early_stop,
                                 uint8_t *out_c, size_t out_cap, uint8_t crc_type,
                                 f63_oai_crc_fn crc_fn, int *crc_ok_out, int *iters_used_out) {
  _Alignas(64) int8_t l_buf[68 * 384];
  int f_bits = k - kprime;
  int it;
  if (!f63_vlen_ok())
    return -2;
  if (!fp || !w || !harq_d || !out_c || z != fp->z || kc != 68 || max_iters < 1 || max_iters > 20)
    return -1;
  if (kprime < 2 * z || f_bits < 0 || k > 22 * z)
    return -1;

  fill_i8_span(l_buf, 0, 2 * z);
  clamp_i16_to_i8_span(harq_d, l_buf + 2 * z, kprime - 2 * z);
  if (f_bits > 0)
    fill_i8_span(l_buf + kprime, 127, f_bits);
  clamp_i16_to_i8_span(harq_d + (k - 2 * z), l_buf + k, kc * z - k);

  if (f63_ldpc_v1024_fast_prepare_i8(fp, w, l_buf) != 0)
    return -1;

  for (it = 0; it < max_iters; it++) {
    int rc = f63_rows_once(fp, w->L, w->R);
    if (rc)
      return rc;
    if (early_stop && it < max_iters - 1) {
      if (f63_syndrome_fast(fp, w->L) == 1) {
        if (f63_ldpc_v1024_fast_export_packed(fp, w, out_c, out_cap, k, f_bits) < 0)
          return -1;
        if (!crc_fn || crc_fn(out_c, (uint32_t)kprime, crc_type)) {
          if (crc_ok_out) *crc_ok_out = 1;
          if (iters_used_out) *iters_used_out = it + 1;
          return 0;
        }
      }
    }
  }

  if (f63_ldpc_v1024_fast_export_packed(fp, w, out_c, out_cap, k, f_bits) < 0)
    return -1;
  if (crc_ok_out)
    *crc_ok_out = (!crc_fn || crc_fn(out_c, (uint32_t)kprime, crc_type)) ? 1 : 0;
  if (iters_used_out)
    *iters_used_out = max_iters;
  return 0;
}

int f63_v1024_fast_fill_ops(struct f63_ldpc_ops *ops) { return f63_fill_ops(ops, 0); }

int f63_v1024_fast_es_fill_ops(struct f63_ldpc_ops *ops) { return f63_fill_ops(ops, 1); }

int f63_v1024_fill_ops(struct f63_ldpc_ops *ops) { return f63_fill_ops(ops, 0); }
