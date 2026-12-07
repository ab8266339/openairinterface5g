/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "d5_bg2_abi.h"
#include <string.h>
#include <riscv_vector.h>

static inline vint8m1_t vla_bg2_abs8(vint8m1_t v, size_t vl) {
    return __riscv_vmax_vv_i8m1(v, __riscv_vneg_v_i8m1(v, vl), vl);
}

static inline vint8m1_t vla_bg2_xor8(vint8m1_t a, vint8m1_t b, size_t vl) {
    return __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vxor_vv_u8m1(
        __riscv_vreinterpret_v_i8m1_u8m1(a), __riscv_vreinterpret_v_i8m1_u8m1(b), vl));
}

static inline void vla_bg2_store_mirror(int16_t *L, const d5_bg2_edge_t *ed, int z, int k,
                                        vint16m2_t neu, size_t vl) {
    int start = (int)ed->shift + k;
    int16_t *at = L + ed->l_off_s + k;
    if (start + (int)vl <= z) {
        __riscv_vse16_v_i16m2(at, neu, vl);
        __riscv_vse16_v_i16m2(at + z, neu, vl);
    } else if (start >= z) {
        __riscv_vse16_v_i16m2(at, neu, vl);
        __riscv_vse16_v_i16m2(at - z, neu, vl);
    } else {
        size_t nlo = (size_t)(z - start);
        size_t nhi = vl - nlo;
        vint16m2_t hi = __riscv_vslidedown_vx_i16m2(neu, nlo, vl);
        int16_t *base = L + (ed->l_off_s - (int)ed->shift);
        __riscv_vse16_v_i16m2(at, neu, nlo);
        __riscv_vse16_v_i16m2(at + z, neu, nlo);
        __riscv_vse16_v_i16m2(base, hi, nhi);
        __riscv_vse16_v_i16m2(base + z, hi, nhi);
    }
}

static int d5_bg2_vla_syndrome_ok(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w) {
    if (!fp || !w || !w->L || w->z_tot != fp->z_tot) return -1;
    const int z = fp->z_tot;
    const int16_t *L = w->L;
    for (int r = 0; r < D5_BG2_ROWS; r++) {
        const d5_bg2_row_t *row = &fp->row[r];
        int deg = (int)row->deg;
        int k = 0;
        while (k < z) {
            size_t vl = __riscv_vsetvl_e16m2((size_t)(z - k));
            vuint16m2_t acc = __riscv_vmv_v_x_u16m2(0, vl);
            for (int j = 0; j < deg; j++) {
                vuint16m2_t u = __riscv_vreinterpret_v_i16m2_u16m2(
                    __riscv_vle16_v_i16m2(L + row->e[j].l_off_s + k, vl));
                acc = __riscv_vxor_vv_u16m2(acc, u, vl);
            }
            vbool8_t neg = __riscv_vmslt_vx_i16m2_b8(__riscv_vreinterpret_v_u16m2_i16m2(acc), 0, vl);
            if (__riscv_vcpop_m_b8(neg, vl) != 0u) return 0;
            k += (int)vl;
        }
    }
    return 1;
}

static int d5_bg2_vla_decode_1cb(const d5_bg2_plan_t *fp, d5_bg2_work_t *w,
                                 const int8_t *llr_52z, int max_iters, int early_stop,
                                 uint8_t *packed_10z_bytes, int *iters_used_out) {
    if (!fp || fp->k_pack != 1 || !w || !llr_52z || max_iters < 1 || max_iters > D5_BG2_MAX_IT) return -1;
    const int z = fp->z_tot;
    int16_t *L = w->L;
    int8_t  *R = w->R;

    for (int e = 0; e < D5_BG2_EDGES; e++) {
        int8_t *rp = R + e * fp->rstride;
        int k = 0;
        while (k < z) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(z - k));
            __riscv_vse8_v_i8m1(rp + k, __riscv_vmv_v_x_i8m1(0, vl), vl);
            k += (int)vl;
        }
    }
    for (int c = 0; c < D5_BG2_COLS; c++) {
        int16_t *dst = L + c * fp->lstride;
        const int8_t *src = llr_52z + c * z;
        int k = 0;
        while (k < z) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(z - k));
            vint16m2_t w16 = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(src + k, vl), vl);
            __riscv_vse16_v_i16m2(dst + k, w16, vl);
            __riscv_vse16_v_i16m2(dst + z + k, w16, vl);
            k += (int)vl;
        }
    }

    int8_t qtmp[D5_BG2_MAX_DEG][128] __attribute__((aligned(64)));
    int used = max_iters;
    for (int it = 0; it < max_iters; it++) {
        for (int r = 0; r < D5_BG2_ROWS; r++) {
            const d5_bg2_row_t *row = &fp->row[r];
            int deg = (int)row->deg;
            int k = 0;
            while (k < z) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(z - k));
                vint8m1_t min1 = __riscv_vmv_v_x_i8m1(127, vl);
                vint8m1_t min2 = __riscv_vmv_v_x_i8m1(127, vl);
                vint8m1_t sgn  = __riscv_vmv_v_x_i8m1(0, vl);
                for (int j = 0; j < deg; j++) {
                    const d5_bg2_edge_t *ed = &row->e[j];
                    vint16m2_t lv = __riscv_vle16_v_i16m2(L + ed->l_off_s + k, vl);
                    vint8m1_t  rv = __riscv_vle8_v_i8m1(R + ed->r_off + k, vl);
                    vint16m2_t sd = __riscv_vssub_vv_i16m2(lv, __riscv_vsext_vf2_i16m2(rv, vl), vl);
                    sd = __riscv_vmin_vx_i16m2(__riscv_vmax_vx_i16m2(sd, -127, vl), 127, vl);
                    vint8m1_t qv = __riscv_vncvt_x_x_w_i8m1(sd, vl);
                    __riscv_vse8_v_i8m1(qtmp[j], qv, vl);
                    vint8m1_t a = vla_bg2_abs8(qv, vl);
                    vint8m1_t old = min1;
                    sgn  = vla_bg2_xor8(sgn, qv, vl);
                    min1 = __riscv_vmin_vv_i8m1(min1, a, vl);
                    min2 = __riscv_vmin_vv_i8m1(min2, __riscv_vmax_vv_i8m1(old, a, vl), vl);
                }
                for (int j = 0; j < deg; j++) {
                    const d5_bg2_edge_t *ed = &row->e[j];
                    vint8m1_t qv  = __riscv_vle8_v_i8m1(qtmp[j], vl);
                    vint8m1_t a   = vla_bg2_abs8(qv, vl);
                    vint8m1_t mex = __riscv_vmerge_vvm_i8m1(min1, min2, __riscv_vmseq_vv_i8m1_b8(a, min1, vl), vl);
                    vint16m2_t wd = __riscv_vmul_vx_i16m2(__riscv_vsext_vf2_i16m2(mex, vl), 3, vl);
                    wd = __riscv_vreinterpret_v_u16m2_i16m2(
                        __riscv_vsrl_vx_u16m2(__riscv_vreinterpret_v_i16m2_u16m2(wd), 2, vl));
                    vint8m1_t mag = __riscv_vncvt_x_x_w_i8m1(wd, vl);
                    vint8m1_t rnew = __riscv_vmerge_vvm_i8m1(
                        mag, __riscv_vneg_v_i8m1(mag, vl),
                        __riscv_vmslt_vx_i8m1_b8(vla_bg2_xor8(sgn, qv, vl), 0, vl), vl);
                    vint16m2_t lv   = __riscv_vle16_v_i16m2(L + ed->l_off_s + k, vl);
                    vint8m1_t  rold = __riscv_vle8_v_i8m1(R + ed->r_off + k, vl);
                    lv = __riscv_vsadd_vv_i16m2(
                        lv, __riscv_vsub_vv_i16m2(__riscv_vsext_vf2_i16m2(rnew, vl),
                                                  __riscv_vsext_vf2_i16m2(rold, vl), vl), vl);
                    __riscv_vse8_v_i8m1(R + ed->r_off + k, rnew, vl);
                    vla_bg2_store_mirror(L, ed, z, k, lv, vl);
                }
                k += (int)vl;
            }
        }
        if (early_stop && d5_bg2_vla_syndrome_ok(fp, w) == 1) {
            used = it + 1;
            break;
        }
    }
    if (iters_used_out) *iters_used_out = used;

    if (packed_10z_bytes) {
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
    return 0;
}

int d5_bg2_vla_fill_ops(d5_bg2_ops_t *ops) {
    if (!ops) return -1;
    ops->decode_1cb   = d5_bg2_vla_decode_1cb;
    ops->decode_kpack = NULL;
    ops->syndrome_ok  = d5_bg2_vla_syndrome_ok;
    return 0;
}
