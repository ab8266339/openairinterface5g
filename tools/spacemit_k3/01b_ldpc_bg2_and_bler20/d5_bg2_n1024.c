/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __riscv_v_fixed_vlen
#error "d5_bg2_n1024.c requires -mrvv-vector-bits=zvl"
#endif
_Static_assert(__riscv_v_fixed_vlen == 1024, "VLEN must be 1024");

#include "d5_bg2_abi.h"
#include <string.h>
#include <riscv_vector.h>

static inline size_t rd_vlenb_bg2(void) {
    size_t v;
    __asm__ volatile("csrr %0, 0xc22" : "=r"(v));
    return v;
}

static inline __attribute__((always_inline)) vint8m1_t bg2_abs8(vint8m1_t v, size_t vl) {
    return __riscv_vmax_vv_i8m1(v, __riscv_vneg_v_i8m1(v, vl), vl);
}

static inline __attribute__((always_inline)) vint8m1_t bg2_xor8(vint8m1_t a, vint8m1_t b, size_t vl) {
    return __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vxor_vv_u8m1(
        __riscv_vreinterpret_v_i8m1_u8m1(a), __riscv_vreinterpret_v_i8m1_u8m1(b), vl));
}

static inline __attribute__((always_inline)) void bg2_store_l(int16_t *restrict L,
                                                              const d5_bg2_edge_t *fe,
                                                              const d5_bg2_tile_t *tl, int z,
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

#define BG2_PASS1(qv, idx)                                                                          \
  do {                                                                                              \
    const d5_bg2_edge_t *fe_ = &row->e[(idx)];                                                      \
    const d5_bg2_tile_t *tl_ = &fe_->tile[ti];                                                      \
    vint16m2_t lv_ = __riscv_vle16_v_i16m2(L + tl_->l_off_tile, vl);                                \
    vint8m1_t rv_  = __riscv_vle8_v_i8m1(R + tl_->r_off_tile, vl);                                  \
    vint16m2_t sd_ = __riscv_vssub_vv_i16m2(lv_, __riscv_vsext_vf2_i16m2(rv_, vl), vl);             \
    sd_ = __riscv_vmin_vx_i16m2(__riscv_vmax_vx_i16m2(sd_, -127, vl), 127, vl);                     \
    (qv) = __riscv_vncvt_x_x_w_i8m1(sd_, vl);                                                       \
    vint8m1_t a_   = bg2_abs8((qv), vl);                                                            \
    vint8m1_t old_ = min1;                                                                          \
    sgn  = bg2_xor8(sgn, (qv), vl);                                                                 \
    min1 = __riscv_vmin_vv_i8m1(min1, a_, vl);                                                      \
    min2 = __riscv_vmin_vv_i8m1(min2, __riscv_vmax_vv_i8m1(old_, a_, vl), vl);                      \
  } while (0)

#define BG2_PASS2(qv, idx)                                                                          \
  do {                                                                                              \
    const d5_bg2_edge_t *fe_ = &row->e[(idx)];                                                      \
    const d5_bg2_tile_t *tl_ = &fe_->tile[ti];                                                      \
    vint8m1_t a_   = bg2_abs8((qv), vl);                                                            \
    vint8m1_t mex_ = __riscv_vmerge_vvm_i8m1(min1, min2, __riscv_vmseq_vv_i8m1_b8(a_, min1, vl), vl); \
    vint16m2_t wd_ = __riscv_vmul_vx_i16m2(__riscv_vsext_vf2_i16m2(mex_, vl), 3, vl);               \
    wd_ = __riscv_vreinterpret_v_u16m2_i16m2(                                                       \
        __riscv_vsrl_vx_u16m2(__riscv_vreinterpret_v_i16m2_u16m2(wd_), 2, vl));                     \
    vint8m1_t mag_  = __riscv_vncvt_x_x_w_i8m1(wd_, vl);                                            \
    vint8m1_t rnew_ = __riscv_vmerge_vvm_i8m1(                                                      \
        mag_, __riscv_vneg_v_i8m1(mag_, vl),                                                        \
        __riscv_vmslt_vx_i8m1_b8(bg2_xor8(sgn, (qv), vl), 0, vl), vl);                              \
    vint16m2_t lv_  = __riscv_vle16_v_i16m2(L + tl_->l_off_tile, vl);                               \
    vint8m1_t rold_ = __riscv_vle8_v_i8m1(R + tl_->r_off_tile, vl);                                 \
    lv_ = __riscv_vsadd_vv_i16m2(                                                                   \
        lv_, __riscv_vsub_vv_i16m2(__riscv_vsext_vf2_i16m2(rnew_, vl),                              \
                                   __riscv_vsext_vf2_i16m2(rold_, vl), vl), vl);                    \
    __riscv_vse8_v_i8m1(R + tl_->r_off_tile, rnew_, vl);                                            \
    bg2_store_l(L, fe_, tl_, z, lv_, vl);                                                           \
  } while (0)

#define BG2_DEF_CHUNK(name, body, ...)                                                              \
  static __attribute__((noinline)) void name(                                                       \
      const d5_bg2_row_t *row, int ti, int16_t *restrict L, int8_t *restrict R, int z, size_t vl) { \
    vint8m1_t __VA_ARGS__;                                                                          \
    vint8m1_t min1 = __riscv_vmv_v_x_i8m1(127, vl);                                                 \
    vint8m1_t min2 = __riscv_vmv_v_x_i8m1(127, vl);                                                 \
    vint8m1_t sgn  = __riscv_vmv_v_x_i8m1(0, vl);                                                   \
    body                                                                                            \
  }

/* BG2 row degrees are strictly in {3, 4, 5, 6, 8, 10} -> <=13 live vector regs -> 0 spills! */
BG2_DEF_CHUNK(bg2_chunk3,  BG2_PASS1(q0,0); BG2_PASS1(q1,1); BG2_PASS1(q2,2);
                           BG2_PASS2(q0,0); BG2_PASS2(q1,1); BG2_PASS2(q2,2);, q0,q1,q2)

BG2_DEF_CHUNK(bg2_chunk4,  BG2_PASS1(q0,0); BG2_PASS1(q1,1); BG2_PASS1(q2,2); BG2_PASS1(q3,3);
                           BG2_PASS2(q0,0); BG2_PASS2(q1,1); BG2_PASS2(q2,2); BG2_PASS2(q3,3);, q0,q1,q2,q3)

BG2_DEF_CHUNK(bg2_chunk5,  BG2_PASS1(q0,0); BG2_PASS1(q1,1); BG2_PASS1(q2,2); BG2_PASS1(q3,3); BG2_PASS1(q4,4);
                           BG2_PASS2(q0,0); BG2_PASS2(q1,1); BG2_PASS2(q2,2); BG2_PASS2(q3,3); BG2_PASS2(q4,4);, q0,q1,q2,q3,q4)

BG2_DEF_CHUNK(bg2_chunk6,  BG2_PASS1(q0,0); BG2_PASS1(q1,1); BG2_PASS1(q2,2); BG2_PASS1(q3,3); BG2_PASS1(q4,4); BG2_PASS1(q5,5);
                           BG2_PASS2(q0,0); BG2_PASS2(q1,1); BG2_PASS2(q2,2); BG2_PASS2(q3,3); BG2_PASS2(q4,4); BG2_PASS2(q5,5);, q0,q1,q2,q3,q4,q5)

BG2_DEF_CHUNK(bg2_chunk8,  BG2_PASS1(q0,0); BG2_PASS1(q1,1); BG2_PASS1(q2,2); BG2_PASS1(q3,3);
                           BG2_PASS1(q4,4); BG2_PASS1(q5,5); BG2_PASS1(q6,6); BG2_PASS1(q7,7);
                           BG2_PASS2(q0,0); BG2_PASS2(q1,1); BG2_PASS2(q2,2); BG2_PASS2(q3,3);
                           BG2_PASS2(q4,4); BG2_PASS2(q5,5); BG2_PASS2(q6,6); BG2_PASS2(q7,7);, q0,q1,q2,q3,q4,q5,q6,q7)

BG2_DEF_CHUNK(bg2_chunk10, BG2_PASS1(q0,0); BG2_PASS1(q1,1); BG2_PASS1(q2,2); BG2_PASS1(q3,3); BG2_PASS1(q4,4);
                           BG2_PASS1(q5,5); BG2_PASS1(q6,6); BG2_PASS1(q7,7); BG2_PASS1(q8,8); BG2_PASS1(q9,9);
                           BG2_PASS2(q0,0); BG2_PASS2(q1,1); BG2_PASS2(q2,2); BG2_PASS2(q3,3); BG2_PASS2(q4,4);
                           BG2_PASS2(q5,5); BG2_PASS2(q6,6); BG2_PASS2(q7,7); BG2_PASS2(q8,8); BG2_PASS2(q9,9);,
                           q0,q1,q2,q3,q4,q5,q6,q7,q8,q9)

#define BG2_TILES(fn)                                                                               \
  do {                                                                                              \
    fn(row, 0, L, R, z, (size_t)vl0);                                                               \
    if (ntiles > 1) fn(row, 1, L, R, z, (size_t)vl1);                                               \
    if (ntiles > 2) fn(row, 2, L, R, z, (size_t)vl2);                                               \
  } while (0)

static inline __attribute__((always_inline)) void bg2_rows_once(const d5_bg2_plan_t *fp,
                                                                int16_t *restrict L,
                                                                int8_t  *restrict R) {
    const int z = fp->z_tot;
    const int ntiles = fp->ntiles;
    const int vl0 = fp->vl[0], vl1 = fp->vl[1], vl2 = fp->vl[2];
    for (int r = 0; r < D5_BG2_ROWS; r++) {
        const d5_bg2_row_t *row = &fp->row[r];
        switch (row->deg) {
            case 3:  BG2_TILES(bg2_chunk3);  break;
            case 4:  BG2_TILES(bg2_chunk4);  break;
            case 5:  BG2_TILES(bg2_chunk5);  break;
            case 6:  BG2_TILES(bg2_chunk6);  break;
            case 8:  BG2_TILES(bg2_chunk8);  break;
            case 10: BG2_TILES(bg2_chunk10); break;
            default: break;
        }
    }
}

static int bg2_syndrome_fast(const d5_bg2_plan_t *fp, const int16_t *restrict L) {
    const int ntiles = fp->ntiles;
    for (int r = 0; r < D5_BG2_ROWS; r++) {
        const d5_bg2_row_t *row = &fp->row[r];
        int deg = (int)row->deg;
        for (int t = 0; t < ntiles; t++) {
            size_t vl = (size_t)fp->vl[t];
            vuint16m2_t acc = __riscv_vreinterpret_v_i16m2_u16m2(
                __riscv_vle16_v_i16m2(L + row->e[0].tile[t].l_off_tile, vl));
            for (int j = 1; j < deg; j++) {
                vuint16m2_t u = __riscv_vreinterpret_v_i16m2_u16m2(
                    __riscv_vle16_v_i16m2(L + row->e[j].tile[t].l_off_tile, vl));
                acc = __riscv_vxor_vv_u16m2(acc, u, vl);
            }
            vbool8_t neg = __riscv_vmslt_vx_i16m2_b8(__riscv_vreinterpret_v_u16m2_i16m2(acc), 0, vl);
            if (__riscv_vcpop_m_b8(neg, vl) != 0u) return 0;
        }
    }
    return 1;
}

static int d5_bg2_n1024_syndrome_ok(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w) {
    if (rd_vlenb_bg2() != 128u) return -2;
    if (!fp || !w || !w->L || w->z_tot != fp->z_tot) return -1;
    return bg2_syndrome_fast(fp, w->L);
}

static int d5_bg2_n1024_decode_1cb(const d5_bg2_plan_t *fp, d5_bg2_work_t *w,
                                   const int8_t *llr_52z, int max_iters, int early_stop,
                                   uint8_t *packed_10z_bytes, int *iters_used_out) {
    if (rd_vlenb_bg2() != 128u || !fp || fp->k_pack != 1 || !w || !llr_52z ||
        max_iters < 1 || max_iters > D5_BG2_MAX_IT) return -1;
    const int z = fp->z_tot;
    const int ntiles = fp->ntiles;
    int16_t *restrict L = w->L;
    int8_t  *restrict R = w->R;

    vint8m1_t zero8 = __riscv_vmv_v_x_i8m1(0, 128);
    for (int e = 0; e < D5_BG2_EDGES; e++) {
        int8_t *rp = R + e * fp->rstride;
        for (int t = 0; t < ntiles; t++)
            __riscv_vse8_v_i8m1(rp + fp->z0[t], zero8, (size_t)fp->vl[t]);
    }
    for (int c = 0; c < D5_BG2_COLS; c++) {
        int16_t *dst = L + c * fp->lstride;
        const int8_t *src = llr_52z + c * z;
        for (int t = 0; t < ntiles; t++) {
            size_t vl = (size_t)fp->vl[t];
            vint16m2_t w16 = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(src + fp->z0[t], vl), vl);
            __riscv_vse16_v_i16m2(dst + fp->z0[t], w16, vl);
            __riscv_vse16_v_i16m2(dst + z + fp->z0[t], w16, vl);
        }
    }

    int used = max_iters;
    for (int it = 0; it < max_iters; it++) {
        bg2_rows_once(fp, L, R);
        if (early_stop && bg2_syndrome_fast(fp, L) == 1) {
            used = it + 1;
            break;
        }
    }
    if (iters_used_out) *iters_used_out = used;

    if (packed_10z_bytes) {
        if ((z & 7) == 0) {
            int col_bytes = z >> 3;
            for (int c = 0; c < D5_BG2_KB; c++) {
                const int16_t *colp = L + c * fp->lstride;
                uint8_t *out = packed_10z_bytes + c * col_bytes;
                for (int t = 0; t < ntiles; t++) {
                    size_t vl = (size_t)fp->vl[t];
                    size_t nb = (vl + 7u) >> 3;
                    uint8_t raw[16] __attribute__((aligned(16)));
                    vint16m2_t lv = __riscv_vle16_v_i16m2(colp + fp->z0[t], vl);
                    __riscv_vsm_v_b8(raw, __riscv_vmslt_vx_i16m2_b8(lv, 0, vl), vl);
                    vuint8m1_t mb = __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(raw, nb), nb);
                    __riscv_vse8_v_u8m1(out + (fp->z0[t] >> 3), mb, nb);
                }
            }
        } else {
            int nbits = D5_BG2_KB * z;
            memset(packed_10z_bytes, 0, (size_t)((nbits + 7) >> 3));
            for (int c = 0; c < D5_BG2_KB; c++) {
                const int16_t *colp = L + c * fp->lstride;
                for (int k = 0; k < z; k++) {
                    int bpos = c * z + k;
                    if (colp[k] < 0)
                        packed_10z_bytes[bpos >> 3] |= (uint8_t)(1u << (7 - (bpos & 7)));
                }
            }
        }
    }
    return 0;
}

/* Intra-Register Sub-Tile Multi-CB Packing for BG2: K_pack=4 (Z=32) & K_pack=2 (Z=64) in 128 lanes */
static int d5_bg2_n1024_decode_kpack(const d5_bg2_plan_t *fp, d5_bg2_work_t *w,
                                     const int8_t *const *llr_cbs, int max_iters, int early_stop,
                                     uint8_t *const *packed_cbs, int *iters_used_out) {
    if (rd_vlenb_bg2() != 128u || !fp || fp->z_tot != 128 || !w || !llr_cbs ||
        max_iters < 1 || max_iters > D5_BG2_MAX_IT) return -1;
    const int kp = fp->k_pack;
    int16_t *restrict L = w->L;
    int8_t  *restrict R = w->R;

    vint8m1_t zero8 = __riscv_vmv_v_x_i8m1(0, 128);
    for (int e = 0; e < D5_BG2_EDGES; e++)
        __riscv_vse8_v_i8m1(R + e * fp->rstride, zero8, 128);

    if (kp == 2) {
        const uint8_t *s0 = (const uint8_t *)llr_cbs[0];
        const uint8_t *s1 = (const uint8_t *)llr_cbs[1];
        for (int c = 0; c < D5_BG2_COLS; c++) {
            vuint8mf2_t v0 = __riscv_vle8_v_u8mf2(s0 + c * 64, 64);
            vuint8mf2_t v1 = __riscv_vle8_v_u8mf2(s1 + c * 64, 64);
            vuint16m1_t u01 = __riscv_vor_vv_u16m1(
                __riscv_vwcvtu_x_x_v_u16m1(v0, 64),
                __riscv_vsll_vx_u16m1(__riscv_vwcvtu_x_x_v_u16m1(v1, 64), 8, 64), 64);
            vint8m1_t pk8 = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vreinterpret_v_u16m1_u8m1(u01));
            vint16m2_t w16 = __riscv_vsext_vf2_i16m2(pk8, 128);
            int16_t *dst = L + c * fp->lstride;
            __riscv_vse16_v_i16m2(dst, w16, 128);
            __riscv_vse16_v_i16m2(dst + 128, w16, 128);
        }
    } else if (kp == 4) {
        const uint8_t *s0 = (const uint8_t *)llr_cbs[0];
        const uint8_t *s1 = (const uint8_t *)llr_cbs[1];
        const uint8_t *s2 = (const uint8_t *)llr_cbs[2];
        const uint8_t *s3 = (const uint8_t *)llr_cbs[3];
        for (int c = 0; c < D5_BG2_COLS; c++) {
            vuint8mf4_t v0 = __riscv_vle8_v_u8mf4(s0 + c * 32, 32);
            vuint8mf4_t v1 = __riscv_vle8_v_u8mf4(s1 + c * 32, 32);
            vuint8mf4_t v2 = __riscv_vle8_v_u8mf4(s2 + c * 32, 32);
            vuint8mf4_t v3 = __riscv_vle8_v_u8mf4(s3 + c * 32, 32);
            vuint16mf2_t u01 = __riscv_vor_vv_u16mf2(
                __riscv_vwcvtu_x_x_v_u16mf2(v0, 32),
                __riscv_vsll_vx_u16mf2(__riscv_vwcvtu_x_x_v_u16mf2(v1, 32), 8, 32), 32);
            vuint16mf2_t u23 = __riscv_vor_vv_u16mf2(
                __riscv_vwcvtu_x_x_v_u16mf2(v2, 32),
                __riscv_vsll_vx_u16mf2(__riscv_vwcvtu_x_x_v_u16mf2(v3, 32), 8, 32), 32);
            vuint32m1_t u0123 = __riscv_vor_vv_u32m1(
                __riscv_vwcvtu_x_x_v_u32m1(u01, 32),
                __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(u23, 32), 16, 32), 32);
            vint8m1_t pk8 = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vreinterpret_v_u32m1_u8m1(u0123));
            vint16m2_t w16 = __riscv_vsext_vf2_i16m2(pk8, 128);
            int16_t *dst = L + c * fp->lstride;
            __riscv_vse16_v_i16m2(dst, w16, 128);
            __riscv_vse16_v_i16m2(dst + 128, w16, 128);
        }
    } else {
        return -1;
    }

    int used = max_iters;
    for (int it = 0; it < max_iters; it++) {
        bg2_rows_once(fp, L, R);
        if (early_stop && bg2_syndrome_fast(fp, L) == 1) {
            used = it + 1;
            break;
        }
    }
    if (iters_used_out) *iters_used_out = used;

    if (packed_cbs) {
        if (kp == 2) {
            for (int c = 0; c < D5_BG2_KB; c++) {
                vint16m2_t lv = __riscv_vle16_v_i16m2(L + c * fp->lstride, 128);
                vuint32m2_t u32 = __riscv_vreinterpret_v_i32m2_u32m2(__riscv_vreinterpret_v_i16m2_i32m2(lv));
                vint16m1_t l0 = __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vncvt_x_x_w_u16m1(u32, 64));
                vint16m1_t l1 = __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vnsrl_wx_u16m1(u32, 16, 64));
                uint8_t raw0[8] __attribute__((aligned(8)));
                uint8_t raw1[8] __attribute__((aligned(8)));
                __riscv_vsm_v_b16(raw0, __riscv_vmslt_vx_i16m1_b16(l0, 0, 64), 64);
                __riscv_vsm_v_b16(raw1, __riscv_vmslt_vx_i16m1_b16(l1, 0, 64), 64);
                __riscv_vse8_v_u8m1(packed_cbs[0] + c * 8, __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(raw0, 8), 8), 8);
                __riscv_vse8_v_u8m1(packed_cbs[1] + c * 8, __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(raw1, 8), 8), 8);
            }
        } else {
            for (int c = 0; c < D5_BG2_KB; c++) {
                vint16m2_t lv = __riscv_vle16_v_i16m2(L + c * fp->lstride, 128);
                vuint64m2_t u64 = __riscv_vreinterpret_v_i64m2_u64m2(__riscv_vreinterpret_v_i16m2_i64m2(lv));
                vuint32m1_t lo32 = __riscv_vncvt_x_x_w_u32m1(u64, 32);
                vuint32m1_t hi32 = __riscv_vnsrl_wx_u32m1(u64, 32, 32);
                vint16mf2_t l0 = __riscv_vreinterpret_v_u16mf2_i16mf2(__riscv_vncvt_x_x_w_u16mf2(lo32, 32));
                vint16mf2_t l1 = __riscv_vreinterpret_v_u16mf2_i16mf2(__riscv_vnsrl_wx_u16mf2(lo32, 16, 32));
                vint16mf2_t l2 = __riscv_vreinterpret_v_u16mf2_i16mf2(__riscv_vncvt_x_x_w_u16mf2(hi32, 32));
                vint16mf2_t l3 = __riscv_vreinterpret_v_u16mf2_i16mf2(__riscv_vnsrl_wx_u16mf2(hi32, 16, 32));
                uint8_t r0[4], r1[4], r2[4], r3[4];
                __riscv_vsm_v_b32(r0, __riscv_vmslt_vx_i16mf2_b32(l0, 0, 32), 32);
                __riscv_vsm_v_b32(r1, __riscv_vmslt_vx_i16mf2_b32(l1, 0, 32), 32);
                __riscv_vsm_v_b32(r2, __riscv_vmslt_vx_i16mf2_b32(l2, 0, 32), 32);
                __riscv_vsm_v_b32(r3, __riscv_vmslt_vx_i16mf2_b32(l3, 0, 32), 32);
                __riscv_vse8_v_u8m1(packed_cbs[0] + c * 4, __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(r0, 4), 4), 4);
                __riscv_vse8_v_u8m1(packed_cbs[1] + c * 4, __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(r1, 4), 4), 4);
                __riscv_vse8_v_u8m1(packed_cbs[2] + c * 4, __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(r2, 4), 4), 4);
                __riscv_vse8_v_u8m1(packed_cbs[3] + c * 4, __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(r3, 4), 4), 4);
            }
        }
    }
    return 0;
}

int d5_bg2_n1024_fill_ops(d5_bg2_ops_t *ops) {
    if (!ops) return -1;
    ops->decode_1cb   = d5_bg2_n1024_decode_1cb;
    ops->decode_kpack = d5_bg2_n1024_decode_kpack;
    ops->syndrome_ok  = d5_bg2_n1024_syndrome_ok;
    return 0;
}
