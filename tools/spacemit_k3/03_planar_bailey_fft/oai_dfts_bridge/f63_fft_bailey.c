/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __riscv_v_fixed_vlen
#error "f63_fft_bailey.c requires -mrvv-vector-bits=zvl"
#endif
_Static_assert(__riscv_v_fixed_vlen == 1024, "VLEN must be 1024");

#include "f63_fft_v1024.h"
#include <riscv_vector.h>

static inline unsigned long rd_vlenb(void) {
  unsigned long v;
  __asm__ volatile("csrr %0, 0xc22" : "=r"(v));
  return v;
}
static inline unsigned rd_frm(void) {
  unsigned v;
  __asm__ volatile("csrr %0, frm" : "=r"(v));
  return v;
}
static inline void wr_frm(unsigned v) {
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
    vfloat32m1_t tr_ = (sgn < 0) ? (bi) : __riscv_vfneg_v_f32m1((bi), 32);      \
    vfloat32m1_t ti_ = (sgn < 0) ? __riscv_vfneg_v_f32m1((br), 32) : (br);      \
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

/* Zero-spill 16-point DIT FFT across 32 lanes (uses 32 registers: 16 re + 16 im -> 0 spills!) */
static inline void fft16_half(float r_buf[32][32], float i_buf[32][32], int half_odd,
                              float out_r[16][32], float out_i[16][32],
                              const float *wc, const float *ws, int sgn) {
  /* Even half loads indices {0,16,8,24,4,20,12,28,2,18,10,26,6,22,14,30};
   * Odd half loads indices  {1,17,9,25,5,21,13,29,3,19,11,27,7,23,15,31}. */
  const int o = half_odd;
  vfloat32m1_t r0 = __riscv_vle32_v_f32m1(r_buf[0 + o], 32),  i0 = __riscv_vle32_v_f32m1(i_buf[0 + o], 32);
  vfloat32m1_t r1 = __riscv_vle32_v_f32m1(r_buf[16 + o], 32), i1 = __riscv_vle32_v_f32m1(i_buf[16 + o], 32);
  vfloat32m1_t r2 = __riscv_vle32_v_f32m1(r_buf[8 + o], 32),  i2 = __riscv_vle32_v_f32m1(i_buf[8 + o], 32);
  vfloat32m1_t r3 = __riscv_vle32_v_f32m1(r_buf[24 + o], 32), i3 = __riscv_vle32_v_f32m1(i_buf[24 + o], 32);
  vfloat32m1_t r4 = __riscv_vle32_v_f32m1(r_buf[4 + o], 32),  i4 = __riscv_vle32_v_f32m1(i_buf[4 + o], 32);
  vfloat32m1_t r5 = __riscv_vle32_v_f32m1(r_buf[20 + o], 32), i5 = __riscv_vle32_v_f32m1(i_buf[20 + o], 32);
  vfloat32m1_t r6 = __riscv_vle32_v_f32m1(r_buf[12 + o], 32), i6 = __riscv_vle32_v_f32m1(i_buf[12 + o], 32);
  vfloat32m1_t r7 = __riscv_vle32_v_f32m1(r_buf[28 + o], 32), i7 = __riscv_vle32_v_f32m1(i_buf[28 + o], 32);
  vfloat32m1_t r8 = __riscv_vle32_v_f32m1(r_buf[2 + o], 32),  i8 = __riscv_vle32_v_f32m1(i_buf[2 + o], 32);
  vfloat32m1_t r9 = __riscv_vle32_v_f32m1(r_buf[18 + o], 32), i9 = __riscv_vle32_v_f32m1(i_buf[18 + o], 32);
  vfloat32m1_t r10 = __riscv_vle32_v_f32m1(r_buf[10 + o], 32),i10 = __riscv_vle32_v_f32m1(i_buf[10 + o], 32);
  vfloat32m1_t r11 = __riscv_vle32_v_f32m1(r_buf[26 + o], 32),i11 = __riscv_vle32_v_f32m1(i_buf[26 + o], 32);
  vfloat32m1_t r12 = __riscv_vle32_v_f32m1(r_buf[6 + o], 32), i12 = __riscv_vle32_v_f32m1(i_buf[6 + o], 32);
  vfloat32m1_t r13 = __riscv_vle32_v_f32m1(r_buf[22 + o], 32),i13 = __riscv_vle32_v_f32m1(i_buf[22 + o], 32);
  vfloat32m1_t r14 = __riscv_vle32_v_f32m1(r_buf[14 + o], 32),i14 = __riscv_vle32_v_f32m1(i_buf[14 + o], 32);
  vfloat32m1_t r15 = __riscv_vle32_v_f32m1(r_buf[30 + o], 32),i15 = __riscv_vle32_v_f32m1(i_buf[30 + o], 32);

  /* m=2 */
  BFLY1(r0,i0,r1,i1);   BFLY1(r2,i2,r3,i3);   BFLY1(r4,i4,r5,i5);   BFLY1(r6,i6,r7,i7);
  BFLY1(r8,i8,r9,i9);   BFLY1(r10,i10,r11,i11); BFLY1(r12,i12,r13,i13); BFLY1(r14,i14,r15,i15);
  /* m=4 */
  BFLY1(r0,i0,r2,i2);   BFLYJ(r1,i1,r3,i3,sgn);
  BFLY1(r4,i4,r6,i6);   BFLYJ(r5,i5,r7,i7,sgn);
  BFLY1(r8,i8,r10,i10); BFLYJ(r9,i9,r11,i11,sgn);
  BFLY1(r12,i12,r14,i14); BFLYJ(r13,i13,r15,i15,sgn);
  /* m=8 */
  BFLY1(r0,i0,r4,i4);   BFLYW(r1,i1,r5,i5,wc[4],ws[4]); BFLYJ(r2,i2,r6,i6,sgn); BFLYW(r3,i3,r7,i7,wc[12],ws[12]);
  BFLY1(r8,i8,r12,i12); BFLYW(r9,i9,r13,i13,wc[4],ws[4]); BFLYJ(r10,i10,r14,i14,sgn); BFLYW(r11,i11,r15,i15,wc[12],ws[12]);
  /* m=16 */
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
                              const float *tw_re, const float *tw_im) {
  _Alignas(64) float er[16][32], ei[16][32], or_[16][32], oi[16][32];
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

/* Pure LMUL=1 slide+merge 32x32 matrix transpose (zero vlse32, zero vrgather!) */
static inline void transpose_32x32(float m[32][32]) {
  vuint32m1_t id = __riscv_vid_v_u32m1(32);
  vbool32_t m1 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 1u, 32), 0u, 32);
  vbool32_t m2 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 2u, 32), 0u, 32);
  vbool32_t m4 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 4u, 32), 0u, 32);
  vbool32_t m8 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 8u, 32), 0u, 32);
  vbool32_t m16 = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(id, 16u, 32), 0u, 32);

#define TSTEP(a, b, sh, mask)                                                   \
  do {                                                                          \
    vfloat32m1_t bu_ = __riscv_vslideup_vx_f32m1((a), (b), (sh), 32);           \
    vfloat32m1_t ad_ = __riscv_vslidedown_vx_f32m1((a), (sh), 32);              \
    (a) = __riscv_vmerge_vvm_f32m1((a), bu_, (mask), 32);                       \
    (b) = __riscv_vmerge_vvm_f32m1(ad_, (b), (mask), 32);                       \
  } while (0)

  /* Process two 16-row halves for s=1,2,4,8 in 16 registers, then s=16 across halves! */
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
                                    const f63_fft_v1024_plan *plan) {
  const float *tw_re = &plan->w1r[0][0];
  const float *tw_im = &plan->w1i[0][0];
  const float *wc = &plan->w2r[0][0];
  const float *ws = &plan->w2i[0][0];
  int sgn = plan->sign;

  fft32_pass(r_buf, i_buf, wc, ws, sgn, tw_re, tw_im);
  transpose_32x32(r_buf);
  transpose_32x32(i_buf);
  fft32_pass(r_buf, i_buf, wc, ws, sgn, NULL, NULL);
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

static void run_1024_one(const f63_fft_v1024_plan *plan, const int16_t *in_iq, int16_t *out_iq) {
  _Alignas(64) float r_buf[32][32];
  _Alignas(64) float i_buf[32][32];

  for (int n1 = 0; n1 < 32; n1++) {
    vint32m1_t pk = __riscv_vle32_v_i32m1((const int32_t *)(in_iq + n1 * 64), 32);
    vint32m1_t re = __riscv_vsra_vx_i32m1(__riscv_vsll_vx_i32m1(pk, 16, 32), 16, 32);
    vint32m1_t im = __riscv_vsra_vx_i32m1(pk, 16, 32);
    __riscv_vse32_v_f32m1(r_buf[n1], __riscv_vfcvt_f_x_v_f32m1(re, 32), 32);
    __riscv_vse32_v_f32m1(i_buf[n1], __riscv_vfcvt_f_x_v_f32m1(im, 32), 32);
  }

  fft1024_core_f32(r_buf, i_buf, plan);

  float scale = plan->scale;
  for (int k0 = 0; k0 < 32; k0++) {
    vfloat32m1_t fr = __riscv_vle32_v_f32m1(r_buf[k0], 32);
    vfloat32m1_t fi = __riscv_vle32_v_f32m1(i_buf[k0], 32);
    pack_f32_to_iq32(fr, fi, scale, out_iq + k0 * 64);
  }
}

static void run_2048_one(const f63_fft_v1024_plan *plan, const int16_t *in_iq, int16_t *out_iq) {
  _Alignas(64) float r0[32][32], i0[32][32];
  _Alignas(64) float r1[32][32], i1[32][32];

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

  fft1024_core_f32(r0, i0, plan);
  fft1024_core_f32(r1, i1, plan);

  float scale = plan->scale;
  for (int k0 = 0; k0 < 32; k0++) {
    uint32_t tmp0[32], tmp1[32];
    pack_f32_to_iq32(__riscv_vle32_v_f32m1(r0[k0], 32), __riscv_vle32_v_f32m1(i0[k0], 32), scale, (int16_t *)tmp0);
    pack_f32_to_iq32(__riscv_vle32_v_f32m1(r1[k0], 32), __riscv_vle32_v_f32m1(i1[k0], 32), scale, (int16_t *)tmp1);
    vuint32m1_t u0 = __riscv_vle32_v_u32m1(tmp0, 32);
    vuint32m1_t u1 = __riscv_vle32_v_u32m1(tmp1, 32);
    vuint64m2_t w0 = __riscv_vwcvtu_x_x_v_u64m2(u0, 32);
    vuint64m2_t w1 = __riscv_vsll_vx_u64m2(__riscv_vwcvtu_x_x_v_u64m2(u1, 32), 32, 32);
    __riscv_vse64_v_u64m2((uint64_t *)(out_iq + k0 * 128), __riscv_vor_vv_u64m2(w0, w1, 32), 32);
  }
}

int f63_fft_v1024_run(const f63_fft_v1024_plan *plan, const int16_t *in_iq, int16_t *out_iq) {
  if (!plan || plan->magic != (uint32_t)F63_FFT_V1024_MAGIC || !in_iq || !out_iq)
    return F63_FFT_V1024_EINVAL;
  if (((uintptr_t)in_iq & 3u) != 0 || ((uintptr_t)out_iq & 3u) != 0)
    return F63_FFT_V1024_EINVAL;
  if (rd_vlenb() != 128ul)
    return F63_FFT_V1024_EBADVLEN;
  unsigned frm = rd_frm();
  wr_frm(0u);
  if (plan->n == 1024)
    run_1024_one(plan, in_iq, out_iq);
  else
    run_2048_one(plan, in_iq, out_iq);
  wr_frm(frm);
  return F63_FFT_V1024_OK;
}

int f63_fft_v1024_run_batch(const f63_fft_v1024_plan *plan, const int16_t *const *in_syms,
                            int16_t *const *out_syms, int n_syms) {
  if (!plan || plan->magic != (uint32_t)F63_FFT_V1024_MAGIC || n_syms < 0)
    return F63_FFT_V1024_EINVAL;
  if (n_syms == 0)
    return 0;
  if (!in_syms || !out_syms)
    return F63_FFT_V1024_EINVAL;
  if (rd_vlenb() != 128ul)
    return F63_FFT_V1024_EBADVLEN;
  unsigned frm = rd_frm();
  wr_frm(0u);
  for (int s = 0; s < n_syms; s++) {
    if (plan->n == 1024)
      run_1024_one(plan, in_syms[s], out_syms[s]);
    else
      run_2048_one(plan, in_syms[s], out_syms[s]);
  }
  wr_frm(frm);
  return F63_FFT_V1024_OK;
}

int f63_fft_v1024_dft_implementation(const f63_fft_v1024_plan *plan, uint8_t sizeidx,
                                     int16_t *input, int16_t *output, unsigned char scale_flag) {
  (void)scale_flag;
  int n = (sizeidx == 37u) ? 1024 : ((sizeidx == 50u) ? 2048 : 0);
  if (!plan || plan->n != n || plan->sign != -1)
    return F63_FFT_V1024_EINVAL;
  return f63_fft_v1024_run(plan, input, output);
}

int f63_fft_v1024_idft_implementation(const f63_fft_v1024_plan *plan, uint8_t sizeidx,
                                      int16_t *input, int16_t *output, unsigned char scale_flag) {
  (void)scale_flag;
  int n = (sizeidx == 37u) ? 1024 : ((sizeidx == 50u) ? 2048 : 0);
  if (!plan || plan->n != n || plan->sign != 1)
    return F63_FFT_V1024_EINVAL;
  return f63_fft_v1024_run(plan, input, output);
}
