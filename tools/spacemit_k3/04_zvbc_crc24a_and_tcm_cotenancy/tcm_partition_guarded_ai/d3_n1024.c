/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __riscv_v_fixed_vlen
#error "d3_n1024.c requires -mrvv-vector-bits=zvl"
#endif
_Static_assert(__riscv_v_fixed_vlen == 1024, "VLEN must be 1024");

#include "d3_fe_mimo_abi.h"
#include <math.h>
#include <riscv_vector.h>

#define D3_Q_SCALE  (1.0f / 8192.0f)
#define D3_LLR_GAIN 24.0f

static inline unsigned rd_frm_d3n(void) {
    unsigned v;
    __asm__ volatile("csrr %0, frm" : "=r"(v));
    return v;
}
static inline void wr_frm_d3n(unsigned v) {
    __asm__ volatile("csrw frm, %0" : : "r"(v & 7u));
}

static inline vuint16mf2_t quant_u8_in_u16(vfloat32m1_t vf, size_t vl) {
    vfloat32m1_t vs = __riscv_vfmul_vf_f32m1(vf, D3_LLR_GAIN, vl);
    vint32m1_t vi32 = __riscv_vfcvt_x_f_v_i32m1(vs, vl);
    vi32 = __riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(vi32, -127, vl), 127, vl);
    vint16mf2_t vi16 = __riscv_vncvt_x_x_w_i16mf2(vi32, vl);
    return __riscv_vand_vx_u16mf2(__riscv_vreinterpret_v_i16mf2_u16mf2(vi16), 0xFFu, vl);
}

static inline void unpack_iq32_to_f32(const int16_t *iq, float scale, size_t vl,
                                      vfloat32m1_t *or_, vfloat32m1_t *oi_) {
    vint32m1_t pk = __riscv_vle32_v_i32m1((const int32_t *)iq, vl);
    vint32m1_t re = __riscv_vsra_vx_i32m1(__riscv_vsll_vx_i32m1(pk, 16, vl), 16, vl);
    vint32m1_t im = __riscv_vsra_vx_i32m1(pk, 16, vl);
    *or_ = __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(re, vl), scale, vl);
    *oi_ = __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(im, vl), scale, vl);
}

static void d3_n1024_siso_fe(int n_re, int qm, float sigma2,
                             const int16_t *rx_grid, const int16_t *ta_rot,
                             const int16_t *dmrs_pilots, int8_t *out_llr,
                             float *work_f32) {
    unsigned frm = rd_frm_d3n();
    wr_frm_d3n(0u);

    int n_pil = n_re / 2;
    float *hr   = work_f32;
    float *hi   = hr + n_re;
    float *eq_r = hi + n_re;
    float *eq_i = eq_r + n_re;
    float *tar  = eq_i + n_re;
    float *tai  = tar + n_re;

    /* 1. Zero-vlseg comb-2 DMRS linear interpolation via vle32 + vfslide1down + u64 bit-interleave */
    for (int m = 0; m < n_pil; ) {
        size_t vl = (size_t)(n_pil - m);
        if (vl > 32u) vl = 32u;
        vfloat32m1_t pr0, pi0;
        unpack_iq32_to_f32(dmrs_pilots + 2 * m, D3_Q_SCALE, vl, &pr0, &pi0);
        float next_r = (m + (int)vl < n_pil) ? ((float)dmrs_pilots[2 * (m + (int)vl)]     * D3_Q_SCALE)
                                             : ((float)dmrs_pilots[2 * (n_pil - 1)]       * D3_Q_SCALE);
        float next_i = (m + (int)vl < n_pil) ? ((float)dmrs_pilots[2 * (m + (int)vl) + 1] * D3_Q_SCALE)
                                             : ((float)dmrs_pilots[2 * (n_pil - 1) + 1]   * D3_Q_SCALE);
        vfloat32m1_t pr1 = __riscv_vfslide1down_vf_f32m1(pr0, next_r, vl);
        vfloat32m1_t pi1 = __riscv_vfslide1down_vf_f32m1(pi0, next_i, vl);
        vfloat32m1_t mr  = __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(pr0, pr1, vl), 0.5f, vl);
        vfloat32m1_t mi  = __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(pi0, pi1, vl), 0.5f, vl);

        vuint64m2_t r_ev = __riscv_vwcvtu_x_x_v_u64m2(__riscv_vreinterpret_v_f32m1_u32m1(pr0), vl);
        vuint64m2_t r_od = __riscv_vsll_vx_u64m2(__riscv_vwcvtu_x_x_v_u64m2(__riscv_vreinterpret_v_f32m1_u32m1(mr), vl), 32, vl);
        __riscv_vse64_v_u64m2((uint64_t *)(hr + 2 * m), __riscv_vor_vv_u64m2(r_ev, r_od, vl), vl);

        vuint64m2_t i_ev = __riscv_vwcvtu_x_x_v_u64m2(__riscv_vreinterpret_v_f32m1_u32m1(pi0), vl);
        vuint64m2_t i_od = __riscv_vsll_vx_u64m2(__riscv_vwcvtu_x_x_v_u64m2(__riscv_vreinterpret_v_f32m1_u32m1(mi), vl), 32, vl);
        __riscv_vse64_v_u64m2((uint64_t *)(hi + 2 * m), __riscv_vor_vv_u64m2(i_ev, i_od, vl), vl);
        m += (int)vl;
    }

    for (int k = 0; k < n_re; ) {
        size_t vl = (size_t)(n_re - k);
        if (vl > 32u) vl = 32u;
        vfloat32m1_t vhr = __riscv_vle32_v_f32m1(hr + k, vl);
        vfloat32m1_t vhi = __riscv_vle32_v_f32m1(hi + k, vl);
        vfloat32m1_t mag2 = __riscv_vfmacc_vv_f32m1(
            __riscv_vfmadd_vv_f32m1(vhr, vhr, __riscv_vfmv_v_f_f32m1(sigma2, vl), vl), vhi, vhi, vl);
        vfloat32m1_t inv = __riscv_vfrdiv_vf_f32m1(mag2, 1.0f, vl);
        __riscv_vse32_v_f32m1(eq_r + k, __riscv_vfmul_vv_f32m1(vhr, inv, vl), vl);
        __riscv_vse32_v_f32m1(eq_i + k, __riscv_vfneg_v_f32m1(__riscv_vfmul_vv_f32m1(vhi, inv, vl), vl), vl);

        vfloat32m1_t tr, ti_pos;
        unpack_iq32_to_f32(ta_rot + 2 * k, D3_Q_SCALE, vl, &tr, &ti_pos);
        __riscv_vse32_v_f32m1(tar + k, tr, vl);
        __riscv_vse32_v_f32m1(tai + k, __riscv_vfneg_v_f32m1(ti_pos, vl), vl);
        k += (int)vl;
    }

    const float d_pam = (qm == 2) ? 0.70710678f :
                        (qm == 4) ? 0.31622777f :
                        (qm == 6) ? 0.15430335f : 0.07669650f;
    const float th2 = 2.0f * d_pam, th4 = 4.0f * d_pam, th8 = 8.0f * d_pam;

    /* Precompute 48-lane LMUL=1 gather index for 64QAM 3-word interleave (stays 100% in vregs, 0 S2L stall!) */
    _Alignas(64) static const uint16_t q64_idx_tbl[64] = {
         0,16,32,  1,17,33,  2,18,34,  3,19,35,  4,20,36,  5,21,37,  6,22,38,  7,23,39,
         8,24,40,  9,25,41, 10,26,42, 11,27,43, 12,28,44, 13,29,45, 14,30,46, 15,31,47,
         0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0
    };
    vuint16m1_t v_q64_idx = __riscv_vle16_v_u16m1(q64_idx_tbl, 48);

    for (int s = 0; s < D3_N_SYMS; s++) {
        float ang = 0.05f * (float)s;
        float cfo_r = cosf(ang), cfo_i = -sinf(ang);
        const int16_t *rxs = rx_grid + (size_t)s * (size_t)(2 * n_re);
        int8_t *dst = out_llr + (size_t)s * (size_t)(n_re * qm);

        for (int k = 0; k < n_re; ) {
            size_t vl = (size_t)(n_re - k);
            if (vl > 32u) vl = 32u;
            vfloat32m1_t yr, yi;
            unpack_iq32_to_f32(rxs + 2 * k, D3_Q_SCALE, vl, &yr, &yi);

            vfloat32m1_t tr = __riscv_vle32_v_f32m1(tar + k, vl);
            vfloat32m1_t ti = __riscv_vle32_v_f32m1(tai + k, vl);
            vfloat32m1_t pr = __riscv_vfnmsac_vf_f32m1(__riscv_vfmul_vf_f32m1(tr, cfo_r, vl), cfo_i, ti, vl);
            vfloat32m1_t pi = __riscv_vfmacc_vf_f32m1(__riscv_vfmul_vf_f32m1(tr, cfo_i, vl), cfo_r, ti, vl);

            vfloat32m1_t dr = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(yr, pr, vl), pi, yi, vl);
            vfloat32m1_t di = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(yr, pi, vl), pr, yi, vl);

            vfloat32m1_t er = __riscv_vle32_v_f32m1(eq_r + k, vl);
            vfloat32m1_t ei = __riscv_vle32_v_f32m1(eq_i + k, vl);
            vfloat32m1_t zr = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(dr, er, vl), ei, di, vl);
            vfloat32m1_t zi = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(dr, ei, vl), er, di, vl);

            vuint16mf2_t b0 = quant_u8_in_u16(zr, vl);
            vuint16mf2_t b1 = quant_u8_in_u16(zi, vl);
            vuint16mf2_t w0 = __riscv_vor_vv_u16mf2(b0, __riscv_vsll_vx_u16mf2(b1, 8, vl), vl);

            if (qm == 2) {
                __riscv_vse16_v_u16mf2((uint16_t *)(dst + k * 2), w0, vl);
            } else if (qm == 4) {
                vfloat32m1_t u1r = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(zr, vl), th2, vl);
                vfloat32m1_t u1i = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(zi, vl), th2, vl);
                vuint16mf2_t w1 = __riscv_vor_vv_u16mf2(quant_u8_in_u16(u1r, vl),
                                                        __riscv_vsll_vx_u16mf2(quant_u8_in_u16(u1i, vl), 8, vl), vl);
                vuint32m1_t pk = __riscv_vor_vv_u32m1(__riscv_vwcvtu_x_x_v_u32m1(w0, vl),
                                                      __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(w1, vl), 16, vl), vl);
                __riscv_vse32_v_u32m1((uint32_t *)(dst + k * 4), pk, vl);
            } else if (qm == 6) {
                vfloat32m1_t u1r = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(zr, vl), th4, vl);
                vfloat32m1_t u1i = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(zi, vl), th4, vl);
                vfloat32m1_t u2r = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(u1r, vl), th2, vl);
                vfloat32m1_t u2i = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(u1i, vl), th2, vl);
                vuint16mf2_t w1 = __riscv_vor_vv_u16mf2(quant_u8_in_u16(u1r, vl),
                                                        __riscv_vsll_vx_u16mf2(quant_u8_in_u16(u1i, vl), 8, vl), vl);
                vuint16mf2_t w2 = __riscv_vor_vv_u16mf2(quant_u8_in_u16(u2r, vl),
                                                        __riscv_vsll_vx_u16mf2(quant_u8_in_u16(u2i, vl), 8, vl), vl);
                /* Pure in-register LMUL=1 pack of two 16-RE halves (48 uint16 each) -> zero vector-to-scalar stall! */
                vuint16m1_t u0 = __riscv_vlmul_ext_v_u16mf2_u16m1(w0);
                vuint16m1_t u1 = __riscv_vlmul_ext_v_u16mf2_u16m1(w1);
                vuint16m1_t u2 = __riscv_vlmul_ext_v_u16mf2_u16m1(w2);
                size_t n_lo = (vl > 16u) ? 16u : vl;
                vuint16m1_t cat0 = __riscv_vslideup_vx_u16m1(u0, u1, 16, 32);
                cat0 = __riscv_vslideup_vx_u16m1(cat0, u2, 32, 48);
                vuint16m1_t pk0 = __riscv_vrgather_vv_u16m1(cat0, v_q64_idx, 3 * n_lo);
                __riscv_vse16_v_u16m1((uint16_t *)(dst + k * 6), pk0, 3 * n_lo);
                if (vl > 16u) {
                    size_t n_hi = vl - 16u;
                    vuint16m1_t h0 = __riscv_vslidedown_vx_u16m1(u0, 16, 16);
                    vuint16m1_t h1 = __riscv_vslidedown_vx_u16m1(u1, 16, 16);
                    vuint16m1_t h2 = __riscv_vslidedown_vx_u16m1(u2, 16, 16);
                    vuint16m1_t cat1 = __riscv_vslideup_vx_u16m1(h0, h1, 16, 32);
                    cat1 = __riscv_vslideup_vx_u16m1(cat1, h2, 32, 48);
                    vuint16m1_t pk1 = __riscv_vrgather_vv_u16m1(cat1, v_q64_idx, 3 * n_hi);
                    __riscv_vse16_v_u16m1((uint16_t *)(dst + (k + 16) * 6), pk1, 3 * n_hi);
                }
            } else {
                vfloat32m1_t u1r = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(zr, vl), th8, vl);
                vfloat32m1_t u1i = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(zi, vl), th8, vl);
                vfloat32m1_t u2r = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(u1r, vl), th4, vl);
                vfloat32m1_t u2i = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(u1i, vl), th4, vl);
                vfloat32m1_t u3r = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(u2r, vl), th2, vl);
                vfloat32m1_t u3i = __riscv_vfrsub_vf_f32m1(__riscv_vfabs_v_f32m1(u2i, vl), th2, vl);
                vuint16mf2_t w1 = __riscv_vor_vv_u16mf2(quant_u8_in_u16(u1r, vl),
                                                        __riscv_vsll_vx_u16mf2(quant_u8_in_u16(u1i, vl), 8, vl), vl);
                vuint16mf2_t w2 = __riscv_vor_vv_u16mf2(quant_u8_in_u16(u2r, vl),
                                                        __riscv_vsll_vx_u16mf2(quant_u8_in_u16(u2i, vl), 8, vl), vl);
                vuint16mf2_t w3 = __riscv_vor_vv_u16mf2(quant_u8_in_u16(u3r, vl),
                                                        __riscv_vsll_vx_u16mf2(quant_u8_in_u16(u3i, vl), 8, vl), vl);
                vuint32m1_t pk_lo = __riscv_vor_vv_u32m1(__riscv_vwcvtu_x_x_v_u32m1(w0, vl),
                                                         __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(w1, vl), 16, vl), vl);
                vuint32m1_t pk_hi = __riscv_vor_vv_u32m1(__riscv_vwcvtu_x_x_v_u32m1(w2, vl),
                                                         __riscv_vsll_vx_u32m1(__riscv_vwcvtu_x_x_v_u32m1(w3, vl), 16, vl), vl);
                vuint64m2_t pk64 = __riscv_vor_vv_u64m2(__riscv_vwcvtu_x_x_v_u64m2(pk_lo, vl),
                                                        __riscv_vsll_vx_u64m2(__riscv_vwcvtu_x_x_v_u64m2(pk_hi, vl), 32, vl), vl);
                __riscv_vse64_v_u64m2((uint64_t *)(dst + k * 8), pk64, vl);
            }
            k += (int)vl;
        }
    }
    wr_frm_d3n(frm);
}

/* Pure unit-stride + vslide 16x16 in-register transpose helper (zero vlse32!) */
static inline void transpose_16x16_aos_to_soa(const float *aos, int rows, float soa[16][32], int col_off) {
    vuint32m1_t id = __riscv_vid_v_u32m1(16);
    vbool32_t m1 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 1u, 16), 0u, 16);
    vbool32_t m2 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 2u, 16), 0u, 16);
    vbool32_t m4 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 4u, 16), 0u, 16);
    vbool32_t m8 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 8u, 16), 0u, 16);
    vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 16);

    #define LD16(r) vfloat32m1_t v##r = ((r) < rows) ? __riscv_vle32_v_f32m1(aos + (r) * 16, 16) : z
    LD16(0);  LD16(1);  LD16(2);  LD16(3);  LD16(4);  LD16(5);  LD16(6);  LD16(7);
    LD16(8);  LD16(9);  LD16(10); LD16(11); LD16(12); LD16(13); LD16(14); LD16(15);
    #undef LD16

    #define T16(a, b, sh, mask) do { \
        vfloat32m1_t bu_ = __riscv_vslideup_vx_f32m1((a), (b), (sh), 16); \
        vfloat32m1_t ad_ = __riscv_vslidedown_vx_f32m1((a), (sh), 16);    \
        (a) = __riscv_vmerge_vvm_f32m1((a), bu_, (mask), 16);             \
        (b) = __riscv_vmerge_vvm_f32m1(ad_, (b), (mask), 16);             \
    } while (0)

    T16(v0,v1,1,m1); T16(v2,v3,1,m1); T16(v4,v5,1,m1); T16(v6,v7,1,m1);
    T16(v8,v9,1,m1); T16(v10,v11,1,m1); T16(v12,v13,1,m1); T16(v14,v15,1,m1);
    T16(v0,v2,2,m2); T16(v1,v3,2,m2); T16(v4,v6,2,m2); T16(v5,v7,2,m2);
    T16(v8,v10,2,m2); T16(v9,v11,2,m2); T16(v12,v14,2,m2); T16(v13,v15,2,m2);
    T16(v0,v4,4,m4); T16(v1,v5,4,m4); T16(v2,v6,4,m4); T16(v3,v7,4,m4);
    T16(v8,v12,4,m4); T16(v9,v13,4,m4); T16(v10,v14,4,m4); T16(v11,v15,4,m4);
    T16(v0,v8,8,m8); T16(v1,v9,8,m8); T16(v2,v10,8,m8); T16(v3,v11,8,m8);
    T16(v4,v12,8,m8); T16(v5,v13,8,m8); T16(v6,v14,8,m8); T16(v7,v15,8,m8);
    #undef T16

    #define ST16(c) __riscv_vse32_v_f32m1(soa[c] + col_off, v##c, 16)
    ST16(0);  ST16(1);  ST16(2);  ST16(3);  ST16(4);  ST16(5);  ST16(6);  ST16(7);
    ST16(8);  ST16(9);  ST16(10); ST16(11); ST16(12); ST16(13); ST16(14); ST16(15);
    #undef ST16
}

static inline void transpose_16x16_soa_to_aos(const float soa[16][32], int col_off, float *aos, int rows) {
    vuint32m1_t id = __riscv_vid_v_u32m1(16);
    vbool32_t m1 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 1u, 16), 0u, 16);
    vbool32_t m2 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 2u, 16), 0u, 16);
    vbool32_t m4 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 4u, 16), 0u, 16);
    vbool32_t m8 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 8u, 16), 0u, 16);

    #define LD16(c) vfloat32m1_t v##c = __riscv_vle32_v_f32m1(soa[c] + col_off, 16)
    LD16(0);  LD16(1);  LD16(2);  LD16(3);  LD16(4);  LD16(5);  LD16(6);  LD16(7);
    LD16(8);  LD16(9);  LD16(10); LD16(11); LD16(12); LD16(13); LD16(14); LD16(15);
    #undef LD16

    #define T16(a, b, sh, mask) do { \
        vfloat32m1_t bu_ = __riscv_vslideup_vx_f32m1((a), (b), (sh), 16); \
        vfloat32m1_t ad_ = __riscv_vslidedown_vx_f32m1((a), (sh), 16);    \
        (a) = __riscv_vmerge_vvm_f32m1((a), bu_, (mask), 16);             \
        (b) = __riscv_vmerge_vvm_f32m1(ad_, (b), (mask), 16);             \
    } while (0)

    T16(v0,v1,1,m1); T16(v2,v3,1,m1); T16(v4,v5,1,m1); T16(v6,v7,1,m1);
    T16(v8,v9,1,m1); T16(v10,v11,1,m1); T16(v12,v13,1,m1); T16(v14,v15,1,m1);
    T16(v0,v2,2,m2); T16(v1,v3,2,m2); T16(v4,v6,2,m2); T16(v5,v7,2,m2);
    T16(v8,v10,2,m2); T16(v9,v11,2,m2); T16(v12,v14,2,m2); T16(v13,v15,2,m2);
    T16(v0,v4,4,m4); T16(v1,v5,4,m4); T16(v2,v6,4,m4); T16(v3,v7,4,m4);
    T16(v8,v12,4,m4); T16(v9,v13,4,m4); T16(v10,v14,4,m4); T16(v11,v15,4,m4);
    T16(v0,v8,8,m8); T16(v1,v9,8,m8); T16(v2,v10,8,m8); T16(v3,v11,8,m8);
    T16(v4,v12,8,m8); T16(v5,v13,8,m8); T16(v6,v14,8,m8); T16(v7,v15,8,m8);
    #undef T16

    #define ST16(r) if ((r) < rows) __riscv_vse32_v_f32m1(aos + (r) * 16, v##r, 16)
    ST16(0);  ST16(1);  ST16(2);  ST16(3);  ST16(4);  ST16(5);  ST16(6);  ST16(7);
    ST16(8);  ST16(9);  ST16(10); ST16(11); ST16(12); ST16(13); ST16(14); ST16(15);
    #undef ST16
}

/* Native-1024 MIMO Step 1: 32-PRB parallel Cholesky with zero strided loads! */
static void d3_n1024_mimo_step1(int n_prb, float sigma2,
                                const float *H_re, const float *H_im,
                                float *W_re, float *W_im) {
    _Alignas(64) float h_soa_r[16][32], h_soa_i[16][32];
    _Alignas(64) float w_soa_r[16][32], w_soa_i[16][32];
    _Alignas(64) float gr[4][4][32], gi[4][4][32], lr[4][4][32], li[4][4][32];
    _Alignas(64) float inv_diag[4][32], zr[4][32], zi[4][32], wr[4][32], wi[4][32];

    for (int p = 0; p < n_prb; p += 32) {
        int rem = n_prb - p;
        size_t vl = (rem > 32) ? 32u : (size_t)rem;
        int r_lo = (rem > 16) ? 16 : rem;
        int r_hi = (rem > 16) ? (rem > 32 ? 16 : rem - 16) : 0;

        transpose_16x16_aos_to_soa(H_re + p * 16, r_lo, h_soa_r, 0);
        transpose_16x16_aos_to_soa(H_im + p * 16, r_lo, h_soa_i, 0);
        if (r_hi > 0) {
            transpose_16x16_aos_to_soa(H_re + (p + 16) * 16, r_hi, h_soa_r, 16);
            transpose_16x16_aos_to_soa(H_im + (p + 16) * 16, r_hi, h_soa_i, 16);
        }

        for (int i = 0; i < 4; i++) {
            for (int j = 0; j <= i; j++) {
                vfloat32m1_t sr = __riscv_vfmv_v_f_f32m1((i == j) ? sigma2 : 0.0f, vl);
                vfloat32m1_t si = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                for (int r = 0; r < 4; r++) {
                    vfloat32m1_t hri = __riscv_vle32_v_f32m1(h_soa_r[r * 4 + i], vl);
                    vfloat32m1_t hii = __riscv_vle32_v_f32m1(h_soa_i[r * 4 + i], vl);
                    vfloat32m1_t hrj = __riscv_vle32_v_f32m1(h_soa_r[r * 4 + j], vl);
                    vfloat32m1_t hij = __riscv_vle32_v_f32m1(h_soa_i[r * 4 + j], vl);
                    sr = __riscv_vfmacc_vv_f32m1(sr, hri, hrj, vl);
                    sr = __riscv_vfmacc_vv_f32m1(sr, hii, hij, vl);
                    if (i != j) {
                        si = __riscv_vfmacc_vv_f32m1(si, hri, hij, vl);
                        si = __riscv_vfnmsac_vv_f32m1(si, hii, hrj, vl);
                    }
                }
                __riscv_vse32_v_f32m1(gr[i][j], sr, vl);
                __riscv_vse32_v_f32m1(gi[i][j], si, vl);
            }
        }

        for (int j = 0; j < 4; j++) {
            vfloat32m1_t diag = __riscv_vle32_v_f32m1(gr[j][j], vl);
            for (int k = 0; k < j; k++) {
                vfloat32m1_t ljk_r = __riscv_vle32_v_f32m1(lr[j][k], vl);
                vfloat32m1_t ljk_i = __riscv_vle32_v_f32m1(li[j][k], vl);
                diag = __riscv_vfnmsac_vv_f32m1(diag, ljk_r, ljk_r, vl);
                diag = __riscv_vfnmsac_vv_f32m1(diag, ljk_i, ljk_i, vl);
            }
            vfloat32m1_t ljj = __riscv_vfsqrt_v_f32m1(diag, vl);
            vfloat32m1_t inv = __riscv_vfrdiv_vf_f32m1(ljj, 1.0f, vl);
            __riscv_vse32_v_f32m1(lr[j][j], ljj, vl);
            __riscv_vse32_v_f32m1(li[j][j], __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
            __riscv_vse32_v_f32m1(inv_diag[j], inv, vl);
            for (int i = j + 1; i < 4; i++) {
                vfloat32m1_t sr = __riscv_vle32_v_f32m1(gr[i][j], vl);
                vfloat32m1_t si = __riscv_vle32_v_f32m1(gi[i][j], vl);
                for (int k = 0; k < j; k++) {
                    vfloat32m1_t lik_r = __riscv_vle32_v_f32m1(lr[i][k], vl);
                    vfloat32m1_t lik_i = __riscv_vle32_v_f32m1(li[i][k], vl);
                    vfloat32m1_t ljk_r = __riscv_vle32_v_f32m1(lr[j][k], vl);
                    vfloat32m1_t ljk_i = __riscv_vle32_v_f32m1(li[j][k], vl);
                    sr = __riscv_vfnmsac_vv_f32m1(sr, lik_r, ljk_r, vl);
                    sr = __riscv_vfnmsac_vv_f32m1(sr, lik_i, ljk_i, vl);
                    si = __riscv_vfnmsac_vv_f32m1(si, lik_i, ljk_r, vl);
                    si = __riscv_vfmacc_vv_f32m1(si, lik_r, ljk_i, vl);
                }
                __riscv_vse32_v_f32m1(lr[i][j], __riscv_vfmul_vv_f32m1(sr, inv, vl), vl);
                __riscv_vse32_v_f32m1(li[i][j], __riscv_vfmul_vv_f32m1(si, inv, vl), vl);
            }
        }

        for (int r = 0; r < 4; r++) {
            for (int i = 0; i < 4; i++) {
                vfloat32m1_t sr = __riscv_vle32_v_f32m1(h_soa_r[r * 4 + i], vl);
                vfloat32m1_t si = __riscv_vfneg_v_f32m1(__riscv_vle32_v_f32m1(h_soa_i[r * 4 + i], vl), vl);
                for (int k = 0; k < i; k++) {
                    vfloat32m1_t lik_r = __riscv_vle32_v_f32m1(lr[i][k], vl);
                    vfloat32m1_t lik_i = __riscv_vle32_v_f32m1(li[i][k], vl);
                    vfloat32m1_t zk_r  = __riscv_vle32_v_f32m1(zr[k], vl);
                    vfloat32m1_t zk_i  = __riscv_vle32_v_f32m1(zi[k], vl);
                    sr = __riscv_vfnmsac_vv_f32m1(sr, lik_r, zk_r, vl);
                    sr = __riscv_vfmacc_vv_f32m1(sr, lik_i, zk_i, vl);
                    si = __riscv_vfnmsac_vv_f32m1(si, lik_r, zk_i, vl);
                    si = __riscv_vfnmsac_vv_f32m1(si, lik_i, zk_r, vl);
                }
                vfloat32m1_t inv = __riscv_vle32_v_f32m1(inv_diag[i], vl);
                __riscv_vse32_v_f32m1(zr[i], __riscv_vfmul_vv_f32m1(sr, inv, vl), vl);
                __riscv_vse32_v_f32m1(zi[i], __riscv_vfmul_vv_f32m1(si, inv, vl), vl);
            }
            for (int i = 3; i >= 0; i--) {
                vfloat32m1_t sr = __riscv_vle32_v_f32m1(zr[i], vl);
                vfloat32m1_t si = __riscv_vle32_v_f32m1(zi[i], vl);
                for (int k = i + 1; k < 4; k++) {
                    vfloat32m1_t lki_r = __riscv_vle32_v_f32m1(lr[k][i], vl);
                    vfloat32m1_t lki_i = __riscv_vle32_v_f32m1(li[k][i], vl);
                    vfloat32m1_t wk_r  = __riscv_vle32_v_f32m1(wr[k], vl);
                    vfloat32m1_t wk_i  = __riscv_vle32_v_f32m1(wi[k], vl);
                    sr = __riscv_vfnmsac_vv_f32m1(sr, lki_r, wk_r, vl);
                    sr = __riscv_vfnmsac_vv_f32m1(sr, lki_i, wk_i, vl);
                    si = __riscv_vfnmsac_vv_f32m1(si, lki_r, wk_i, vl);
                    si = __riscv_vfmacc_vv_f32m1(si, lki_i, wk_r, vl);
                }
                vfloat32m1_t inv = __riscv_vle32_v_f32m1(inv_diag[i], vl);
                vfloat32m1_t w_r = __riscv_vfmul_vv_f32m1(sr, inv, vl);
                vfloat32m1_t w_i = __riscv_vfmul_vv_f32m1(si, inv, vl);
                __riscv_vse32_v_f32m1(wr[i], w_r, vl);
                __riscv_vse32_v_f32m1(wi[i], w_i, vl);
                __riscv_vse32_v_f32m1(w_soa_r[i * 4 + r], w_r, vl);
                __riscv_vse32_v_f32m1(w_soa_i[i * 4 + r], w_i, vl);
            }
        }

        transpose_16x16_soa_to_aos(w_soa_r, 0, W_re + p * 16, r_lo);
        transpose_16x16_soa_to_aos(w_soa_i, 0, W_im + p * 16, r_lo);
        if (r_hi > 0) {
            transpose_16x16_soa_to_aos(w_soa_r, 16, W_re + (p + 16) * 16, r_hi);
            transpose_16x16_soa_to_aos(w_soa_i, 16, W_im + (p + 16) * 16, r_hi);
        }
    }
}

/* Native-1024 MIMO Step 2: Symbol-outer sequential streaming over pre-tiled 32-RE weights! */
static void d3_n1024_mimo_step2(int n_prb,
                                const float *W_re, const float *W_im,
                                const float *y_re, const float *y_im,
                                float *xhat_re, float *xhat_im,
                                float *work_f32) {
    int n_re = 12 * n_prb;
    int n_tiles = (n_re + 31) / 32;
    /* Pre-tile W once per slot into [n_tiles][32][32] (max 103 * 4 KiB = 412 KiB; fits in 2-block TCM or L2!) */
    _Alignas(64) float stk_tiles[104][32][32];
    float (*tiles)[32][32] = work_f32 ? (float (*)[32][32])work_f32 : stk_tiles;

    for (int t = 0; t < n_tiles; t++) {
        int k = t * 32;
        size_t vl = (size_t)(n_re - k);
        if (vl > 32u) vl = 32u;
        size_t filled = 0;
        while (filled < vl) {
            int sc_abs = k + (int)filled;
            int p = sc_abs / 12;
            int rem_in_prb = 12 - (sc_abs - p * 12);
            size_t chunk = vl - filled;
            if (chunk > (size_t)rem_in_prb) chunk = (size_t)rem_in_prb;
            const float *wr = W_re + p * 16;
            const float *wi = W_im + p * 16;
            for (int idx = 0; idx < 16; idx++) {
                __riscv_vse32_v_f32m1(tiles[t][idx]      + filled, __riscv_vfmv_v_f_f32m1(wr[idx], chunk), chunk);
                __riscv_vse32_v_f32m1(tiles[t][16 + idx] + filled, __riscv_vfmv_v_f_f32m1(wi[idx], chunk), chunk);
            }
            filled += chunk;
        }
    }

    /* Symbol-outer loop: only 8 contiguous unit-stride streams active at a time -> max DRAM/L2 prefetcher BW! */
    for (int s = 0; s < D3_N_SYMS; s++) {
        const float *ysr_base = y_re + (size_t)s * 4u * (size_t)n_re;
        const float *ysi_base = y_im + (size_t)s * 4u * (size_t)n_re;
        float *xsr_base = xhat_re + (size_t)s * 4u * (size_t)n_re;
        float *xsi_base = xhat_im + (size_t)s * 4u * (size_t)n_re;

        for (int t = 0; t < n_tiles; t++) {
            int k = t * 32;
            size_t vl = (size_t)(n_re - k);
            if (vl > 32u) vl = 32u;

            vfloat32m1_t yr0 = __riscv_vle32_v_f32m1(ysr_base + 0 * n_re + k, vl);
            vfloat32m1_t yi0 = __riscv_vle32_v_f32m1(ysi_base + 0 * n_re + k, vl);
            vfloat32m1_t yr1 = __riscv_vle32_v_f32m1(ysr_base + 1 * n_re + k, vl);
            vfloat32m1_t yi1 = __riscv_vle32_v_f32m1(ysi_base + 1 * n_re + k, vl);
            vfloat32m1_t yr2 = __riscv_vle32_v_f32m1(ysr_base + 2 * n_re + k, vl);
            vfloat32m1_t yi2 = __riscv_vle32_v_f32m1(ysi_base + 2 * n_re + k, vl);
            vfloat32m1_t yr3 = __riscv_vle32_v_f32m1(ysr_base + 3 * n_re + k, vl);
            vfloat32m1_t yi3 = __riscv_vle32_v_f32m1(ysi_base + 3 * n_re + k, vl);

            for (int l = 0; l < 4; l++) {
                vfloat32m1_t wr0 = __riscv_vle32_v_f32m1(tiles[t][l*4+0], vl), wi0 = __riscv_vle32_v_f32m1(tiles[t][16+l*4+0], vl);
                vfloat32m1_t wr1 = __riscv_vle32_v_f32m1(tiles[t][l*4+1], vl), wi1 = __riscv_vle32_v_f32m1(tiles[t][16+l*4+1], vl);
                vfloat32m1_t wr2 = __riscv_vle32_v_f32m1(tiles[t][l*4+2], vl), wi2 = __riscv_vle32_v_f32m1(tiles[t][16+l*4+2], vl);
                vfloat32m1_t wr3 = __riscv_vle32_v_f32m1(tiles[t][l*4+3], vl), wi3 = __riscv_vle32_v_f32m1(tiles[t][16+l*4+3], vl);

                vfloat32m1_t ar = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(wr0, yr0, vl), wi0, yi0, vl);
                ar = __riscv_vfnmsac_vv_f32m1(__riscv_vfmacc_vv_f32m1(ar, wr1, yr1, vl), wi1, yi1, vl);
                ar = __riscv_vfnmsac_vv_f32m1(__riscv_vfmacc_vv_f32m1(ar, wr2, yr2, vl), wi2, yi2, vl);
                ar = __riscv_vfnmsac_vv_f32m1(__riscv_vfmacc_vv_f32m1(ar, wr3, yr3, vl), wi3, yi3, vl);

                vfloat32m1_t ai = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(wr0, yi0, vl), wi0, yr0, vl);
                ai = __riscv_vfmacc_vv_f32m1(__riscv_vfmacc_vv_f32m1(ai, wr1, yi1, vl), wi1, yr1, vl);
                ai = __riscv_vfmacc_vv_f32m1(__riscv_vfmacc_vv_f32m1(ai, wr2, yi2, vl), wi2, yr2, vl);
                ai = __riscv_vfmacc_vv_f32m1(__riscv_vfmacc_vv_f32m1(ai, wr3, yi3, vl), wi3, yr3, vl);

                __riscv_vse32_v_f32m1(xsr_base + l * n_re + k, ar, vl);
                __riscv_vse32_v_f32m1(xsi_base + l * n_re + k, ai, vl);
            }
        }
    }
}

int d3_n1024_fill_ops(d3_ops_t *ops) {
    if (!ops) return -1;
    ops->siso_fe = d3_n1024_siso_fe;
    ops->mimo_step1_weights = d3_n1024_mimo_step1;
    ops->mimo_step2_apply = d3_n1024_mimo_step2;
    return 0;
}
