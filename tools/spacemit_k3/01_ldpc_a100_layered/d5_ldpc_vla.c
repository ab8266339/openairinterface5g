/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "d5_ldpc_abi.h"
#include <string.h>
#include <riscv_vector.h>

static inline vint8m1_t vla_abs8(vint8m1_t v, size_t vl) {
    return __riscv_vmax_vv_i8m1(v, __riscv_vneg_v_i8m1(v, vl), vl);
}

static inline vint8m1_t vla_xor8(vint8m1_t a, vint8m1_t b, size_t vl) {
    return __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vxor_vv_u8m1(
        __riscv_vreinterpret_v_i8m1_u8m1(a), __riscv_vreinterpret_v_i8m1_u8m1(b), vl));
}

static inline void vla_store_mirror(int16_t *L, int col, int shift, int k, int z, vint16m2_t neu, size_t vl) {
    int base = col * D5_LSTRIDE(z);
    int start = shift + k;
    if (start >= z) start -= z;
    if (start + (int)vl <= z) {
        __riscv_vse16_v_i16m2(L + base + start, neu, vl);
        __riscv_vse16_v_i16m2(L + base + z + start, neu, vl);
    } else {
        size_t nlo = (size_t)(z - start);
        size_t nhi = vl - nlo;
        vint16m2_t hi = __riscv_vslidedown_vx_i16m2(neu, nlo, vl);
        __riscv_vse16_v_i16m2(L + base + start, neu, nlo);
        __riscv_vse16_v_i16m2(L + base + z + start, neu, nlo);
        __riscv_vse16_v_i16m2(L + base, hi, nhi);
        __riscv_vse16_v_i16m2(L + base + z, hi, nhi);
    }
}

static int d5_vla_decode_1cb(const d5_ldpc_plan_t *fp, d5_ldpc_work_t *w,
                             const int8_t *llr_68z, int iters, uint8_t *packed_22z_bytes) {
    if (!fp || fp->k_pack != 1 || !w || !llr_68z) return -1;
    const int z = fp->z_tot;
    int16_t *restrict L = w->L;
    int8_t  *restrict R = w->R;

    /* Prepare R = 0 and circular mirror L */
    for (int e = 0; e < D5_BG1_EDGES; e++) {
        int8_t *rp = R + e * fp->rstride;
        int k = 0;
        while (k < z) {
            size_t vl = __riscv_vsetvl_e8m2((size_t)(z - k));
            __riscv_vse8_v_i8m2(rp + k, __riscv_vmv_v_x_i8m2(0, vl), vl);
            k += (int)vl;
        }
    }
    for (int c = 0; c < D5_BG1_COLS; c++) {
        int16_t *dst = L + c * fp->lstride;
        const int8_t *src = llr_68z + c * z;
        int k = 0;
        while (k < z) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(z - k));
            vint16m2_t w16 = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(src + k, vl), vl);
            __riscv_vse16_v_i16m2(dst + k, w16, vl);
            __riscv_vse16_v_i16m2(dst + z + k, w16, vl);
            k += (int)vl;
        }
    }

    int8_t qbuf[D5_BG1_MAX_DEG][128] __attribute__((aligned(64)));
    for (int it = 0; it < iters; it++) {
        for (int r = 0; r < D5_BG1_ROWS; r++) {
            const d5_row_desc_t *row = &fp->row[r];
            int deg = (int)row->deg;
            int k = 0;
            while (k < z) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(z - k));
                vint8m1_t min1 = __riscv_vmv_v_x_i8m1(127, vl);
                vint8m1_t min2 = __riscv_vmv_v_x_i8m1(127, vl);
                vint8m1_t sgn  = __riscv_vmv_v_x_i8m1(0, vl);

                for (int j = 0; j < deg; j++) {
                    const d5_edge_desc_t *ed = &row->e[j];
                    vint16m2_t lv = __riscv_vle16_v_i16m2(L + ed->l_off_s + k, vl);
                    vint8m1_t  rv = __riscv_vle8_v_i8m1(R + ed->r_off + k, vl);
                    vint16m2_t sd = __riscv_vssub_vv_i16m2(lv, __riscv_vsext_vf2_i16m2(rv, vl), vl);
                    sd = __riscv_vmin_vx_i16m2(__riscv_vmax_vx_i16m2(sd, -127, vl), 127, vl);
                    vint8m1_t qv = __riscv_vncvt_x_x_w_i8m1(sd, vl);
                    __riscv_vse8_v_i8m1(qbuf[j], qv, vl);
                    vint8m1_t a = vla_abs8(qv, vl);
                    vint8m1_t old = min1;
                    sgn  = vla_xor8(sgn, qv, vl);
                    min1 = __riscv_vmin_vv_i8m1(min1, a, vl);
                    min2 = __riscv_vmin_vv_i8m1(min2, __riscv_vmax_vv_i8m1(old, a, vl), vl);
                }

                for (int j = 0; j < deg; j++) {
                    const d5_edge_desc_t *ed = &row->e[j];
                    vint8m1_t qv = __riscv_vle8_v_i8m1(qbuf[j], vl);
                    vint8m1_t a  = vla_abs8(qv, vl);
                    vint8m1_t mex = __riscv_vmerge_vvm_i8m1(min1, min2, __riscv_vmseq_vv_i8m1_b8(a, min1, vl), vl);
                    vint16m2_t wide = __riscv_vmul_vx_i16m2(__riscv_vsext_vf2_i16m2(mex, vl), 3, vl);
                    wide = __riscv_vreinterpret_v_u16m2_i16m2(
                        __riscv_vsrl_vx_u16m2(__riscv_vreinterpret_v_i16m2_u16m2(wide), 2, vl));
                    vint8m1_t mag = __riscv_vncvt_x_x_w_i8m1(wide, vl);
                    vint8m1_t rnew = __riscv_vmerge_vvm_i8m1(
                        mag, __riscv_vneg_v_i8m1(mag, vl),
                        __riscv_vmslt_vx_i8m1_b8(vla_xor8(sgn, qv, vl), 0, vl), vl);
                    vint16m2_t lv = __riscv_vle16_v_i16m2(L + ed->l_off_s + k, vl);
                    vint8m1_t rold = __riscv_vle8_v_i8m1(R + ed->r_off + k, vl);
                    lv = __riscv_vsadd_vv_i16m2(
                        lv, __riscv_vsub_vv_i16m2(__riscv_vsext_vf2_i16m2(rnew, vl),
                                                  __riscv_vsext_vf2_i16m2(rold, vl), vl), vl);
                    __riscv_vse8_v_i8m1(R + ed->r_off + k, rnew, vl);
                    vla_store_mirror(L, (int)ed->col, (int)ed->shift, k, z, lv, vl);
                }
                k += (int)vl;
            }
        }
    }

    if (packed_22z_bytes) {
        int col_bytes = z >> 3;
        for (int c = 0; c < D5_BG1_KB; c++) {
            const int16_t *colp = L + c * fp->lstride;
            uint8_t *out = packed_22z_bytes + c * col_bytes;
            int k = 0;
            while (k < z) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(z - k));
                if (k + (int)vl < z && (vl & 7u) != 0u) vl &= ~7u;
                size_t nb = (vl + 7u) >> 3;
                uint8_t raw[16] __attribute__((aligned(16)));
                vint16m2_t lv = __riscv_vle16_v_i16m2(colp + k, vl);
                vbool8_t neg = __riscv_vmslt_vx_i16m2_b8(lv, 0, vl);
                __riscv_vsm_v_b8(raw, neg, vl);
                vuint8m1_t mb = __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(raw, nb), nb);
                __riscv_vse8_v_u8m1(out + (k >> 3), mb, nb);
                k += (int)vl;
            }
        }
    }
    return 0;
}

int d5_vla_fill_ops(d5_ldpc_ops_t *ops) {
    if (!ops) return -1;
    ops->decode_1cb = d5_vla_decode_1cb;
    ops->decode_kpack = NULL;
    return 0;
}
