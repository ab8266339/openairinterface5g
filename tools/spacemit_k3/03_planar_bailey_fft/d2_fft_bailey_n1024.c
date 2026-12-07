/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __riscv_v_fixed_vlen
#error "d2_fft_bailey_n1024.c requires -mrvv-vector-bits=zvl"
#endif
_Static_assert(__riscv_v_fixed_vlen == 1024, "VLEN must be 1024");

#include "d2_fft_abi.h"
#include <riscv_vector.h>

static inline unsigned long rd_vlenb_b(void) {
    unsigned long v;
    __asm__ volatile("csrr %0, 0xc22" : "=r"(v));
    return v;
}
static inline unsigned rd_frm_b(void) {
    unsigned v;
    __asm__ volatile("csrr %0, frm" : "=r"(v));
    return v;
}
static inline void wr_frm_b(unsigned v) {
    __asm__ volatile("csrw frm, %0" : : "r"(v & 7u));
}

#define BFLY1(ar, ai, br, bi)                                                   \
  do {                                                                          \
    vfloat32m1_t tr_ = (br), ti_ = (bi);                                        \
    (br) = __riscv_vfsub_vv_f32m1((ar), tr_, 32);                               \
    (bi) = __riscv_vfsub_vv_f32m1((ai), ti_, 32);                               \
    (ar) = __riscv_vfadd_vv_f32m1((ar), tr_, 32);                               \
    (ai) = __riscv_vfadd_vv_f32m1((ai), ti_, 32);                               \
  } while (0)

#define BFLYJ(ar, ai, br, bi, sgn)                                              \
  do {                                                                          \
    vfloat32m1_t tr_ = ((sgn) < 0) ? (bi) : __riscv_vfneg_v_f32m1((bi), 32);    \
    vfloat32m1_t ti_ = ((sgn) < 0) ? __riscv_vfneg_v_f32m1((br), 32) : (br);    \
    (br) = __riscv_vfsub_vv_f32m1((ar), tr_, 32);                               \
    (bi) = __riscv_vfsub_vv_f32m1((ai), ti_, 32);                               \
    (ar) = __riscv_vfadd_vv_f32m1((ar), tr_, 32);                               \
    (ai) = __riscv_vfadd_vv_f32m1((ai), ti_, 32);                               \
  } while (0)

#define BFLYW(ar, ai, br, bi, wr, wi)                                           \
  do {                                                                          \
    vfloat32m1_t tr_ = __riscv_vfnmsac_vf_f32m1(                                \
        __riscv_vfmul_vf_f32m1((br), (wr), 32), (wi), (bi), 32);                \
    vfloat32m1_t ti_ = __riscv_vfmacc_vf_f32m1(                                 \
        __riscv_vfmul_vf_f32m1((br), (wi), 32), (wr), (bi), 32);                \
    (br) = __riscv_vfsub_vv_f32m1((ar), tr_, 32);                               \
    (bi) = __riscv_vfsub_vv_f32m1((ai), ti_, 32);                               \
    (ar) = __riscv_vfadd_vv_f32m1((ar), tr_, 32);                               \
    (ai) = __riscv_vfadd_vv_f32m1((ai), ti_, 32);                               \
  } while (0)

/* Zero-spill 16-point DIT FFT across 32 lanes (32 vfloat32m1_t regs -> 0 spills) */
static inline void fft16_half(float r_buf[32][32], float i_buf[32][32], int half_odd,
                              float out_r[16][32], float out_i[16][32],
                              const float *wc, const float *ws, int sgn) {
    const int o = half_odd;
    vfloat32m1_t r0  = __riscv_vle32_v_f32m1(r_buf[0 + o], 32),  i0  = __riscv_vle32_v_f32m1(i_buf[0 + o], 32);
    vfloat32m1_t r1  = __riscv_vle32_v_f32m1(r_buf[16 + o], 32), i1  = __riscv_vle32_v_f32m1(i_buf[16 + o], 32);
    vfloat32m1_t r2  = __riscv_vle32_v_f32m1(r_buf[8 + o], 32),  i2  = __riscv_vle32_v_f32m1(i_buf[8 + o], 32);
    vfloat32m1_t r3  = __riscv_vle32_v_f32m1(r_buf[24 + o], 32), i3  = __riscv_vle32_v_f32m1(i_buf[24 + o], 32);
    vfloat32m1_t r4  = __riscv_vle32_v_f32m1(r_buf[4 + o], 32),  i4  = __riscv_vle32_v_f32m1(i_buf[4 + o], 32);
    vfloat32m1_t r5  = __riscv_vle32_v_f32m1(r_buf[20 + o], 32), i5  = __riscv_vle32_v_f32m1(i_buf[20 + o], 32);
    vfloat32m1_t r6  = __riscv_vle32_v_f32m1(r_buf[12 + o], 32), i6  = __riscv_vle32_v_f32m1(i_buf[12 + o], 32);
    vfloat32m1_t r7  = __riscv_vle32_v_f32m1(r_buf[28 + o], 32), i7  = __riscv_vle32_v_f32m1(i_buf[28 + o], 32);
    vfloat32m1_t r8  = __riscv_vle32_v_f32m1(r_buf[2 + o], 32),  i8  = __riscv_vle32_v_f32m1(i_buf[2 + o], 32);
    vfloat32m1_t r9  = __riscv_vle32_v_f32m1(r_buf[18 + o], 32), i9  = __riscv_vle32_v_f32m1(i_buf[18 + o], 32);
    vfloat32m1_t r10 = __riscv_vle32_v_f32m1(r_buf[10 + o], 32), i10 = __riscv_vle32_v_f32m1(i_buf[10 + o], 32);
    vfloat32m1_t r11 = __riscv_vle32_v_f32m1(r_buf[26 + o], 32), i11 = __riscv_vle32_v_f32m1(i_buf[26 + o], 32);
    vfloat32m1_t r12 = __riscv_vle32_v_f32m1(r_buf[6 + o], 32),  i12 = __riscv_vle32_v_f32m1(i_buf[6 + o], 32);
    vfloat32m1_t r13 = __riscv_vle32_v_f32m1(r_buf[22 + o], 32), i13 = __riscv_vle32_v_f32m1(i_buf[22 + o], 32);
    vfloat32m1_t r14 = __riscv_vle32_v_f32m1(r_buf[14 + o], 32), i14 = __riscv_vle32_v_f32m1(i_buf[14 + o], 32);
    vfloat32m1_t r15 = __riscv_vle32_v_f32m1(r_buf[30 + o], 32), i15 = __riscv_vle32_v_f32m1(i_buf[30 + o], 32);

    BFLY1(r0,i0,r1,i1);     BFLY1(r2,i2,r3,i3);     BFLY1(r4,i4,r5,i5);     BFLY1(r6,i6,r7,i7);
    BFLY1(r8,i8,r9,i9);     BFLY1(r10,i10,r11,i11); BFLY1(r12,i12,r13,i13); BFLY1(r14,i14,r15,i15);

    BFLY1(r0,i0,r2,i2);     BFLYJ(r1,i1,r3,i3,sgn);
    BFLY1(r4,i4,r6,i6);     BFLYJ(r5,i5,r7,i7,sgn);
    BFLY1(r8,i8,r10,i10);   BFLYJ(r9,i9,r11,i11,sgn);
    BFLY1(r12,i12,r14,i14); BFLYJ(r13,i13,r15,i15,sgn);

    BFLY1(r0,i0,r4,i4);     BFLYW(r1,i1,r5,i5,wc[4],ws[4]);   BFLYJ(r2,i2,r6,i6,sgn);     BFLYW(r3,i3,r7,i7,wc[12],ws[12]);
    BFLY1(r8,i8,r12,i12);   BFLYW(r9,i9,r13,i13,wc[4],ws[4]); BFLYJ(r10,i10,r14,i14,sgn); BFLYW(r11,i11,r15,i15,wc[12],ws[12]);

    BFLY1(r0,i0,r8,i8);
    BFLYW(r1,i1,r9,i9,wc[2],ws[2]);
    BFLYW(r2,i2,r10,i10,wc[4],ws[4]);
    BFLYW(r3,i3,r11,i11,wc[6],ws[6]);
    BFLYJ(r4,i4,r12,i12,sgn);
    BFLYW(r5,i5,r13,i13,wc[10],ws[10]);
    BFLYW(r6,i6,r14,i14,wc[12],ws[12]);
    BFLYW(r7,i7,r15,i15,wc[14],ws[14]);

#define ST16(k) __riscv_vse32_v_f32m1(out_r[k], r##k, 32); __riscv_vse32_v_f32m1(out_i[k], i##k, 32)
    ST16(0); ST16(1); ST16(2); ST16(3); ST16(4); ST16(5); ST16(6); ST16(7);
    ST16(8); ST16(9); ST16(10);ST16(11);ST16(12);ST16(13);ST16(14);ST16(15);
#undef ST16
}

static inline void fft32_pass(float buf_r[32][32], float buf_i[32][32],
                              const float *wc, const float *ws, int sgn,
                              const float *tw_re, const float *tw_im,
                              float scratch_4k[4][16][32]) {
    float (*er)[32]  = scratch_4k[0];
    float (*ei)[32]  = scratch_4k[1];
    float (*or_)[32] = scratch_4k[2];
    float (*oi)[32]  = scratch_4k[3];
    fft16_half(buf_r, buf_i, 0, er, ei, wc, ws, sgn);
    fft16_half(buf_r, buf_i, 1, or_, oi, wc, ws, sgn);

    for (int j = 0; j < 16; j++) {
        vfloat32m1_t ar = __riscv_vle32_v_f32m1(er[j], 32);
        vfloat32m1_t ai = __riscv_vle32_v_f32m1(ei[j], 32);
        vfloat32m1_t br = __riscv_vle32_v_f32m1(or_[j], 32);
        vfloat32m1_t bi = __riscv_vle32_v_f32m1(oi[j], 32);
        if (j == 0) {
            BFLY1(ar, ai, br, bi);
        } else if (j == 8) {
            BFLYJ(ar, ai, br, bi, sgn);
        } else {
            BFLYW(ar, ai, br, bi, wc[j], ws[j]);
        }
        if (tw_re) {
            if (j > 0) {
                vfloat32m1_t wr0 = __riscv_vle32_v_f32m1(tw_re + j * 32, 32);
                vfloat32m1_t wi0 = __riscv_vle32_v_f32m1(tw_im + j * 32, 32);
                vfloat32m1_t nr0 = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(ar, wr0, 32), wi0, ai, 32);
                vfloat32m1_t ni0 = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(ar, wi0, 32), wr0, ai, 32);
                ar = nr0; ai = ni0;
            }
            vfloat32m1_t wr1 = __riscv_vle32_v_f32m1(tw_re + (j + 16) * 32, 32);
            vfloat32m1_t wi1 = __riscv_vle32_v_f32m1(tw_im + (j + 16) * 32, 32);
            vfloat32m1_t nr1 = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(br, wr1, 32), wi1, bi, 32);
            vfloat32m1_t ni1 = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(br, wi1, 32), wr1, bi, 32);
            br = nr1; bi = ni1;
        }
        __riscv_vse32_v_f32m1(buf_r[j], ar, 32);
        __riscv_vse32_v_f32m1(buf_i[j], ai, 32);
        __riscv_vse32_v_f32m1(buf_r[j + 16], br, 32);
        __riscv_vse32_v_f32m1(buf_i[j + 16], bi, 32);
    }
}

static inline void transpose_32x32(float m[32][32]) {
    vuint32m1_t id = __riscv_vid_v_u32m1(32);
    vbool32_t m1  = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 1u, 32), 0u, 32);
    vbool32_t m2  = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 2u, 32), 0u, 32);
    vbool32_t m4  = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 4u, 32), 0u, 32);
    vbool32_t m8  = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 8u, 32), 0u, 32);
    vbool32_t m16 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 16u, 32), 0u, 32);

#define TSTEP(a, b, sh, mask)                                                   \
  do {                                                                          \
    vfloat32m1_t bu_ = __riscv_vslideup_vx_f32m1((a), (b), (sh), 32);           \
    vfloat32m1_t ad_ = __riscv_vslidedown_vx_f32m1((a), (sh), 32);              \
    (a) = __riscv_vmerge_vvm_f32m1((a), bu_, (mask), 32);                       \
    (b) = __riscv_vmerge_vvm_f32m1(ad_, (b), (mask), 32);                       \
  } while (0)

    for (int h = 0; h < 32; h += 16) {
        vfloat32m1_t v0 = __riscv_vle32_v_f32m1(m[h+0], 32),  v1 = __riscv_vle32_v_f32m1(m[h+1], 32);
        vfloat32m1_t v2 = __riscv_vle32_v_f32m1(m[h+2], 32),  v3 = __riscv_vle32_v_f32m1(m[h+3], 32);
        vfloat32m1_t v4 = __riscv_vle32_v_f32m1(m[h+4], 32),  v5 = __riscv_vle32_v_f32m1(m[h+5], 32);
        vfloat32m1_t v6 = __riscv_vle32_v_f32m1(m[h+6], 32),  v7 = __riscv_vle32_v_f32m1(m[h+7], 32);
        vfloat32m1_t v8 = __riscv_vle32_v_f32m1(m[h+8], 32),  v9 = __riscv_vle32_v_f32m1(m[h+9], 32);
        vfloat32m1_t v10 = __riscv_vle32_v_f32m1(m[h+10], 32),v11 = __riscv_vle32_v_f32m1(m[h+11], 32);
        vfloat32m1_t v12 = __riscv_vle32_v_f32m1(m[h+12], 32),v13 = __riscv_vle32_v_f32m1(m[h+13], 32);
        vfloat32m1_t v14 = __riscv_vle32_v_f32m1(m[h+14], 32),v15 = __riscv_vle32_v_f32m1(m[h+15], 32);

        TSTEP(v0,v1,1,m1); TSTEP(v2,v3,1,m1); TSTEP(v4,v5,1,m1); TSTEP(v6,v7,1,m1);
        TSTEP(v8,v9,1,m1); TSTEP(v10,v11,1,m1); TSTEP(v12,v13,1,m1); TSTEP(v14,v15,1,m1);

        TSTEP(v0,v2,2,m2); TSTEP(v1,v3,2,m2); TSTEP(v4,v6,2,m2); TSTEP(v5,v7,2,m2);
        TSTEP(v8,v10,2,m2); TSTEP(v9,v11,2,m2); TSTEP(v12,v14,2,m2); TSTEP(v13,v15,2,m2);

        TSTEP(v0,v4,4,m4); TSTEP(v1,v5,4,m4); TSTEP(v2,v6,4,m4); TSTEP(v3,v7,4,m4);
        TSTEP(v8,v12,4,m4); TSTEP(v9,v13,4,m4); TSTEP(v10,v14,4,m4); TSTEP(v11,v15,4,m4);

        TSTEP(v0,v8,8,m8); TSTEP(v1,v9,8,m8); TSTEP(v2,v10,8,m8); TSTEP(v3,v11,8,m8);
        TSTEP(v4,v12,8,m8); TSTEP(v5,v13,8,m8); TSTEP(v6,v14,8,m8); TSTEP(v7,v15,8,m8);

        __riscv_vse32_v_f32m1(m[h+0], v0, 32);   __riscv_vse32_v_f32m1(m[h+1], v1, 32);
        __riscv_vse32_v_f32m1(m[h+2], v2, 32);   __riscv_vse32_v_f32m1(m[h+3], v3, 32);
        __riscv_vse32_v_f32m1(m[h+4], v4, 32);   __riscv_vse32_v_f32m1(m[h+5], v5, 32);
        __riscv_vse32_v_f32m1(m[h+6], v6, 32);   __riscv_vse32_v_f32m1(m[h+7], v7, 32);
        __riscv_vse32_v_f32m1(m[h+8], v8, 32);   __riscv_vse32_v_f32m1(m[h+9], v9, 32);
        __riscv_vse32_v_f32m1(m[h+10], v10, 32); __riscv_vse32_v_f32m1(m[h+11], v11, 32);
        __riscv_vse32_v_f32m1(m[h+12], v12, 32); __riscv_vse32_v_f32m1(m[h+13], v13, 32);
        __riscv_vse32_v_f32m1(m[h+14], v14, 32); __riscv_vse32_v_f32m1(m[h+15], v15, 32);
    }

    for (int k = 0; k < 16; k++) {
        vfloat32m1_t a = __riscv_vle32_v_f32m1(m[k], 32);
        vfloat32m1_t b = __riscv_vle32_v_f32m1(m[k + 16], 32);
        TSTEP(a, b, 16, m16);
        __riscv_vse32_v_f32m1(m[k], a, 32);
        __riscv_vse32_v_f32m1(m[k + 16], b, 32);
    }
#undef TSTEP
}

static inline void fft1024_core_f32(float r_buf[32][32], float i_buf[32][32],
                                    const d2_bailey_plan_t *plan, float scratch_4k[4][16][32]) {
    const float *tw_re = &plan->w1r[0][0];
    const float *tw_im = &plan->w1i[0][0];
    const float *wc = plan->wc32;
    const float *ws = plan->ws32;
    int sgn = plan->sign;

    fft32_pass(r_buf, i_buf, wc, ws, sgn, tw_re, tw_im, scratch_4k);
    transpose_32x32(r_buf);
    transpose_32x32(i_buf);
    fft32_pass(r_buf, i_buf, wc, ws, sgn, NULL, NULL, scratch_4k);
}

static inline void pack_f32_to_iq32(vfloat32m1_t fr, vfloat32m1_t fi, float scale, int16_t *dst_iq) {
    fr = __riscv_vfmul_vf_f32m1(fr, scale, 32);
    fi = __riscv_vfmul_vf_f32m1(fi, scale, 32);
    vint32m1_t ir = __riscv_vfcvt_x_f_v_i32m1(fr, 32);
    vint32m1_t ii = __riscv_vfcvt_x_f_v_i32m1(fi, 32);
    ir = __riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(ir, -32768, 32), 32767, 32);
    ii = __riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(ii, -32768, 32), 32767, 32);
    vuint32m1_t ur = __riscv_vand_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(ir), 0xffffu, 32);
    vuint32m1_t ui = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(ii), 16, 32);
    vuint32m1_t pk = __riscv_vor_vv_u32m1(ur, ui, 32);
    __riscv_vse32_v_u32m1((uint32_t *)dst_iq, pk, 32);
}

static void run_1024_one(const d2_bailey_plan_t *plan, const int16_t *in_iq, int16_t *out_iq, float *tcm) {
    _Alignas(64) float stk_r[32][32], stk_i[32][32], stk_s[4][16][32];
    float (*r_buf)[32] = tcm ? (float (*)[32])(tcm + 0)    : stk_r;
    float (*i_buf)[32] = tcm ? (float (*)[32])(tcm + 1024) : stk_i;
    float (*sc4k)[16][32] = tcm ? (float (*)[16][32])(tcm + 2048) : stk_s;

    for (int n1 = 0; n1 < 32; n1++) {
        vint32m1_t pk = __riscv_vle32_v_i32m1((const int32_t *)(in_iq + n1 * 64), 32);
        vint32m1_t re = __riscv_vsra_vx_i32m1(__riscv_vsll_vx_i32m1(pk, 16, 32), 16, 32);
        vint32m1_t im = __riscv_vsra_vx_i32m1(pk, 16, 32);
        __riscv_vse32_v_f32m1(r_buf[n1], __riscv_vfcvt_f_x_v_f32m1(re, 32), 32);
        __riscv_vse32_v_f32m1(i_buf[n1], __riscv_vfcvt_f_x_v_f32m1(im, 32), 32);
    }

    fft1024_core_f32(r_buf, i_buf, plan, sc4k);

    float scale = plan->scale;
    for (int k0 = 0; k0 < 32; k0++) {
        vfloat32m1_t fr = __riscv_vle32_v_f32m1(r_buf[k0], 32);
        vfloat32m1_t fi = __riscv_vle32_v_f32m1(i_buf[k0], 32);
        pack_f32_to_iq32(fr, fi, scale, out_iq + k0 * 64);
    }
}

static void run_2048_one(const d2_bailey_plan_t *plan, const int16_t *in_iq, int16_t *out_iq, float *tcm) {
    _Alignas(64) float stk_r0[32][32], stk_i0[32][32], stk_r1[32][32], stk_i1[32][32], stk_s[4][16][32];
    float (*r0)[32] = tcm ? (float (*)[32])(tcm + 0)    : stk_r0;
    float (*i0)[32] = tcm ? (float (*)[32])(tcm + 1024) : stk_i0;
    float (*r1)[32] = tcm ? (float (*)[32])(tcm + 2048) : stk_r1;
    float (*i1)[32] = tcm ? (float (*)[32])(tcm + 3072) : stk_i1;
    float (*sc4k)[16][32] = tcm ? (float (*)[16][32])(tcm + 4096) : stk_s;

    for (int n1 = 0; n1 < 32; n1++) {
        vint32m1_t pk_a = __riscv_vle32_v_i32m1((const int32_t *)(in_iq + n1 * 64), 32);
        vint32m1_t pk_b = __riscv_vle32_v_i32m1((const int32_t *)(in_iq + 2048 + n1 * 64), 32);
        vfloat32m1_t ar = __riscv_vfcvt_f_x_v_f32m1(__riscv_vsra_vx_i32m1(__riscv_vsll_vx_i32m1(pk_a, 16, 32), 16, 32), 32);
        vfloat32m1_t ai = __riscv_vfcvt_f_x_v_f32m1(__riscv_vsra_vx_i32m1(pk_a, 16, 32), 32);
        vfloat32m1_t br = __riscv_vfcvt_f_x_v_f32m1(__riscv_vsra_vx_i32m1(__riscv_vsll_vx_i32m1(pk_b, 16, 32), 16, 32), 32);
        vfloat32m1_t bi = __riscv_vfcvt_f_x_v_f32m1(__riscv_vsra_vx_i32m1(pk_b, 16, 32), 32);

        __riscv_vse32_v_f32m1(r0[n1], __riscv_vfadd_vv_f32m1(ar, br, 32), 32);
        __riscv_vse32_v_f32m1(i0[n1], __riscv_vfadd_vv_f32m1(ai, bi, 32), 32);

        vfloat32m1_t dr = __riscv_vfsub_vv_f32m1(ar, br, 32);
        vfloat32m1_t di = __riscv_vfsub_vv_f32m1(ai, bi, 32);
        vfloat32m1_t wr = __riscv_vle32_v_f32m1(plan->r2wr + n1 * 32, 32);
        vfloat32m1_t wi = __riscv_vle32_v_f32m1(plan->r2wi + n1 * 32, 32);
        __riscv_vse32_v_f32m1(r1[n1], __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(dr, wr, 32), wi, di, 32), 32);
        __riscv_vse32_v_f32m1(i1[n1], __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(dr, wi, 32), wr, di, 32), 32);
    }

    fft1024_core_f32(r0, i0, plan, sc4k);
    fft1024_core_f32(r1, i1, plan, sc4k);

    float scale = plan->scale;
    for (int k0 = 0; k0 < 32; k0++) {
        _Alignas(64) uint32_t tmp0[32], tmp1[32];
        pack_f32_to_iq32(__riscv_vle32_v_f32m1(r0[k0], 32), __riscv_vle32_v_f32m1(i0[k0], 32), scale, (int16_t *)tmp0);
        pack_f32_to_iq32(__riscv_vle32_v_f32m1(r1[k0], 32), __riscv_vle32_v_f32m1(i1[k0], 32), scale, (int16_t *)tmp1);
        vuint32m1_t u0 = __riscv_vle32_v_u32m1(tmp0, 32);
        vuint32m1_t u1 = __riscv_vle32_v_u32m1(tmp1, 32);
        vuint64m2_t w0 = __riscv_vwcvtu_x_x_v_u64m2(u0, 32);
        vuint64m2_t w1 = __riscv_vsll_vx_u64m2(__riscv_vwcvtu_x_x_v_u64m2(u1, 32), 32, 32);
        __riscv_vse64_v_u64m2((uint64_t *)(out_iq + k0 * 128), __riscv_vor_vv_u64m2(w0, w1, 32), 32);
    }
}

/* NEW: Zero-Spill DIT Radix-4 x 1024 for N=4096 (100 MHz 5G NR carrier!) */
static void run_4096_one(const d2_bailey_plan_t *plan, const int16_t *in_iq, int16_t *out_iq, float *tcm) {
    _Alignas(64) float stk_r[4][32][32], stk_i[4][32][32], stk_s[4][16][32];
    float (*r_sub)[32][32] = tcm ? (float (*)[32][32])(tcm + 0)    : stk_r;
    float (*i_sub)[32][32] = tcm ? (float (*)[32][32])(tcm + 4096) : stk_i;
    float (*sc4k)[16][32]  = tcm ? (float (*)[16][32])(tcm + 8192) : stk_s;

    /* 1. Unit-stride vle64 + 2-stage vnsrl mod-4 deinterleave (zero vlseg, zero vrgather!) */
    for (int n1 = 0; n1 < 32; n1++) {
        /* 128 complex samples = 256 int16 = 64 uint64 */
        vuint16m4_t raw = __riscv_vle16_v_u16m4((const uint16_t *)(in_iq + n1 * 256), 256);
        vuint64m4_t q   = __riscv_vreinterpret_v_u16m4_u64m4(raw);
        vuint32m2_t ev  = __riscv_vncvt_x_x_w_u32m2(q, 64);
        vuint32m2_t od  = __riscv_vnsrl_wx_u32m2(q, 32, 64);
        vuint64m2_t ev64 = __riscv_vreinterpret_v_u32m2_u64m2(ev);
        vuint64m2_t od64 = __riscv_vreinterpret_v_u32m2_u64m2(od);

        vint32m1_t pk0 = __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vncvt_x_x_w_u32m1(ev64, 32));
        vint32m1_t pk2 = __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vnsrl_wx_u32m1(ev64, 32, 32));
        vint32m1_t pk1 = __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vncvt_x_x_w_u32m1(od64, 32));
        vint32m1_t pk3 = __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vnsrl_wx_u32m1(od64, 32, 32));

        #define UNPK_SUB(R, PK) do { \
            vint32m1_t re_ = __riscv_vsra_vx_i32m1(__riscv_vsll_vx_i32m1((PK), 16, 32), 16, 32); \
            vint32m1_t im_ = __riscv_vsra_vx_i32m1((PK), 16, 32); \
            __riscv_vse32_v_f32m1(r_sub[R][n1], __riscv_vfcvt_f_x_v_f32m1(re_, 32), 32); \
            __riscv_vse32_v_f32m1(i_sub[R][n1], __riscv_vfcvt_f_x_v_f32m1(im_, 32), 32); \
        } while (0)
        UNPK_SUB(0, pk0);
        UNPK_SUB(1, pk1);
        UNPK_SUB(2, pk2);
        UNPK_SUB(3, pk3);
        #undef UNPK_SUB
    }

    /* 2. Four zero-spill 1024-point Bailey transforms */
    fft1024_core_f32(r_sub[0], i_sub[0], plan, sc4k);
    fft1024_core_f32(r_sub[1], i_sub[1], plan, sc4k);
    fft1024_core_f32(r_sub[2], i_sub[2], plan, sc4k);
    fft1024_core_f32(r_sub[3], i_sub[3], plan, sc4k);

    /* 3. Unit-stride Radix-4 twiddle combine + contiguous 4-quarter Q15 pack */
    float scale = plan->scale;
    int sgn = plan->sign;
    for (int k0 = 0; k0 < 32; k0++) {
        int off = k0 * 32;
        vfloat32m1_t a0r = __riscv_vle32_v_f32m1(r_sub[0][k0], 32);
        vfloat32m1_t a0i = __riscv_vle32_v_f32m1(i_sub[0][k0], 32);

        vfloat32m1_t y2r = __riscv_vle32_v_f32m1(r_sub[2][k0], 32);
        vfloat32m1_t y2i = __riscv_vle32_v_f32m1(i_sub[2][k0], 32);
        vfloat32m1_t w2r = __riscv_vle32_v_f32m1(plan->r4w2r + off, 32);
        vfloat32m1_t w2i = __riscv_vle32_v_f32m1(plan->r4w2i + off, 32);
        vfloat32m1_t a2r = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(y2r, w2r, 32), w2i, y2i, 32);
        vfloat32m1_t a2i = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(y2r, w2i, 32), w2r, y2i, 32);

        vfloat32m1_t s02r = __riscv_vfadd_vv_f32m1(a0r, a2r, 32);
        vfloat32m1_t s02i = __riscv_vfadd_vv_f32m1(a0i, a2i, 32);
        vfloat32m1_t d02r = __riscv_vfsub_vv_f32m1(a0r, a2r, 32);
        vfloat32m1_t d02i = __riscv_vfsub_vv_f32m1(a0i, a2i, 32);

        vfloat32m1_t y1r = __riscv_vle32_v_f32m1(r_sub[1][k0], 32);
        vfloat32m1_t y1i = __riscv_vle32_v_f32m1(i_sub[1][k0], 32);
        vfloat32m1_t w1r = __riscv_vle32_v_f32m1(plan->r4w1r + off, 32);
        vfloat32m1_t w1i = __riscv_vle32_v_f32m1(plan->r4w1i + off, 32);
        vfloat32m1_t a1r = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(y1r, w1r, 32), w1i, y1i, 32);
        vfloat32m1_t a1i = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(y1r, w1i, 32), w1r, y1i, 32);

        vfloat32m1_t y3r = __riscv_vle32_v_f32m1(r_sub[3][k0], 32);
        vfloat32m1_t y3i = __riscv_vle32_v_f32m1(i_sub[3][k0], 32);
        vfloat32m1_t w3r = __riscv_vle32_v_f32m1(plan->r4w3r + off, 32);
        vfloat32m1_t w3i = __riscv_vle32_v_f32m1(plan->r4w3i + off, 32);
        vfloat32m1_t a3r = __riscv_vfnmsac_vv_f32m1(__riscv_vfmul_vv_f32m1(y3r, w3r, 32), w3i, y3i, 32);
        vfloat32m1_t a3i = __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(y3r, w3i, 32), w3r, y3i, 32);

        vfloat32m1_t s13r = __riscv_vfadd_vv_f32m1(a1r, a3r, 32);
        vfloat32m1_t s13i = __riscv_vfadd_vv_f32m1(a1i, a3i, 32);
        vfloat32m1_t d13r = __riscv_vfsub_vv_f32m1(a1r, a3r, 32);
        vfloat32m1_t d13i = __riscv_vfsub_vv_f32m1(a1i, a3i, 32);

        /* Quarter 0: X[k] = s02 + s13 */
        pack_f32_to_iq32(__riscv_vfadd_vv_f32m1(s02r, s13r, 32),
                         __riscv_vfadd_vv_f32m1(s02i, s13i, 32),
                         scale, out_iq + 0 * 2048 + k0 * 64);
        /* Quarter 2: X[k + 2048] = s02 - s13 */
        pack_f32_to_iq32(__riscv_vfsub_vv_f32m1(s02r, s13r, 32),
                         __riscv_vfsub_vv_f32m1(s02i, s13i, 32),
                         scale, out_iq + 2 * 2048 + k0 * 64);

        if (sgn < 0) {
            /* W4^1 = -j: (-j)*(d13r + j*d13i) = d13i - j*d13r */
            pack_f32_to_iq32(__riscv_vfadd_vv_f32m1(d02r, d13i, 32),
                             __riscv_vfsub_vv_f32m1(d02i, d13r, 32),
                             scale, out_iq + 1 * 2048 + k0 * 64);
            pack_f32_to_iq32(__riscv_vfsub_vv_f32m1(d02r, d13i, 32),
                             __riscv_vfadd_vv_f32m1(d02i, d13r, 32),
                             scale, out_iq + 3 * 2048 + k0 * 64);
        } else {
            /* W4^1 = +j: (+j)*(d13r + j*d13i) = -d13i + j*d13r */
            pack_f32_to_iq32(__riscv_vfsub_vv_f32m1(d02r, d13i, 32),
                             __riscv_vfadd_vv_f32m1(d02i, d13r, 32),
                             scale, out_iq + 1 * 2048 + k0 * 64);
            pack_f32_to_iq32(__riscv_vfadd_vv_f32m1(d02r, d13i, 32),
                             __riscv_vfsub_vv_f32m1(d02i, d13r, 32),
                             scale, out_iq + 3 * 2048 + k0 * 64);
        }
    }
}

static int d2_bailey_run_one(const d2_bailey_plan_t *p, const int16_t *in_iq, int16_t *out_iq, float *tcm) {
    if (!p || p->magic != D2_FFT_MAGIC || !in_iq || !out_iq) return -1;
    if (rd_vlenb_b() != 128ul) return -2;
    unsigned frm = rd_frm_b();
    wr_frm_b(0u);
    if (p->n == 1024) run_1024_one(p, in_iq, out_iq, tcm);
    else if (p->n == 2048) run_2048_one(p, in_iq, out_iq, tcm);
    else run_4096_one(p, in_iq, out_iq, tcm);
    wr_frm_b(frm);
    return 0;
}

static int d2_bailey_run_slot14(const d2_bailey_plan_t *p, const int16_t *in_slot, int16_t *out_slot, float *tcm) {
    if (!p || p->magic != D2_FFT_MAGIC || !in_slot || !out_slot) return -1;
    if (rd_vlenb_b() != 128ul) return -2;
    int stride = 2 * p->n;
    unsigned frm = rd_frm_b();
    wr_frm_b(0u);
    for (int s = 0; s < 14; s++) {
        const int16_t *si = in_slot + s * stride;
        int16_t *so = out_slot + s * stride;
        if (p->n == 1024) run_1024_one(p, si, so, tcm);
        else if (p->n == 2048) run_2048_one(p, si, so, tcm);
        else run_4096_one(p, si, so, tcm);
    }
    wr_frm_b(frm);
    return 0;
}

int d2_bailey_fill_ops(d2_bailey_ops_t *ops) {
    if (!ops) return -1;
    ops->run_one = d2_bailey_run_one;
    ops->run_slot14 = d2_bailey_run_slot14;
    return 0;
}
