/*
 * RVV two-pass min-sum CN for SpacemiT K3.
 * General path: e8m4. Low degree 3/4: keep edge vectors across passes
 * (saves reload bandwidth — common BG1 groups).
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */
#ifndef NR_LDPC_CNPROC_RVV_H
#define NR_LDPC_CNPROC_RVV_H

#include <stdint.h>
#include <riscv_vector.h>

static inline void nrLDPC_cnProc_group_2pass_rvv_m4(int8_t *cnProcBuf,
                                                   int8_t *cnProcBufRes,
                                                   uint32_t numBN,
                                                   uint32_t nEl,
                                                   uint32_t byteOff)
{
  for (uint32_t i = 0; i < nEl;) {
    size_t vl = __riscv_vsetvl_e8m4(nEl - i);
    vint8m4_t vmin1 = __riscv_vmv_v_x_i8m4(127, vl);
    vint8m4_t vmin2 = __riscv_vmv_v_x_i8m4(127, vl);
    vint8m4_t vsgn_xor = __riscv_vmv_v_x_i8m4(0, vl);

    for (uint32_t k = 0; k < numBN; k++) {
      if (k + 1 < numBN)
        __builtin_prefetch(cnProcBuf + (size_t)(k + 1) * byteOff + i, 0, 3);
      vint8m4_t vk = __riscv_vle8_v_i8m4(cnProcBuf + (size_t)k * byteOff + i, vl);
      vint8m4_t vak_s = __riscv_vmax_vv_i8m4(vk, __riscv_vneg_v_i8m4(vk, vl), vl);
      vuint8m4_t vak = __riscv_vreinterpret_v_i8m4_u8m4(vak_s);
      vuint8m4_t u1 = __riscv_vreinterpret_v_i8m4_u8m4(vmin1);
      vuint8m4_t u2 = __riscv_vreinterpret_v_i8m4_u8m4(vmin2);
      vsgn_xor = __riscv_vxor_vv_i8m4(vsgn_xor, vk, vl);
      vmin1 = __riscv_vreinterpret_v_u8m4_i8m4(__riscv_vminu_vv_u8m4(u1, vak, vl));
      vmin2 = __riscv_vreinterpret_v_u8m4_i8m4(
          __riscv_vminu_vv_u8m4(u2, __riscv_vmaxu_vv_u8m4(u1, vak, vl), vl));
    }

    for (uint32_t k = 0; k < numBN; k++) {
      if (k + 1 < numBN)
        __builtin_prefetch(cnProcBuf + (size_t)(k + 1) * byteOff + i, 0, 3);
      vint8m4_t vk = __riscv_vle8_v_i8m4(cnProcBuf + (size_t)k * byteOff + i, vl);
      vint8m4_t vak_s = __riscv_vmax_vv_i8m4(vk, __riscv_vneg_v_i8m4(vk, vl), vl);
      vbool2_t eq = __riscv_vmseq_vv_i8m4_b2(vak_s, vmin1, vl);
      vint8m4_t out_mag = __riscv_vmerge_vvm_i8m4(vmin1, vmin2, eq, vl);
      vint8m4_t other_xor = __riscv_vxor_vv_i8m4(vsgn_xor, vk, vl);
      vbool2_t neg = __riscv_vmslt_vx_i8m4_b2(other_xor, 0, vl);
      vint8m4_t out = __riscv_vmerge_vvm_i8m4(
          out_mag, __riscv_vneg_v_i8m4(out_mag, vl), neg, vl);
      __riscv_vse8_v_i8m4(cnProcBufRes + (size_t)k * byteOff + i, out, vl);
    }
    i += (uint32_t)vl;
  }
}

/** Emit one CN output from kept edge + min1/min2/sign. */
static inline void nrLDPC_cn_emit_m4(int8_t *po,
                                     vint8m4_t vk,
                                     vint8m4_t vmin1,
                                     vint8m4_t vmin2,
                                     vint8m4_t vsgn_xor,
                                     size_t vl)
{
  vint8m4_t vak_s = __riscv_vmax_vv_i8m4(vk, __riscv_vneg_v_i8m4(vk, vl), vl);
  vbool2_t eq = __riscv_vmseq_vv_i8m4_b2(vak_s, vmin1, vl);
  vint8m4_t out_mag = __riscv_vmerge_vvm_i8m4(vmin1, vmin2, eq, vl);
  vint8m4_t other_xor = __riscv_vxor_vv_i8m4(vsgn_xor, vk, vl);
  vbool2_t neg = __riscv_vmslt_vx_i8m4_b2(other_xor, 0, vl);
  vint8m4_t out = __riscv_vmerge_vvm_i8m4(
      out_mag, __riscv_vneg_v_i8m4(out_mag, vl), neg, vl);
  __riscv_vse8_v_i8m4(po, out, vl);
}

static inline void nrLDPC_cnProc_group_deg3_rvv(int8_t *cnProcBuf,
                                               int8_t *cnProcBufRes,
                                               uint32_t nEl,
                                               uint32_t byteOff)
{
  for (uint32_t i = 0; i < nEl;) {
    size_t vl = __riscv_vsetvl_e8m4(nEl - i);
    vint8m4_t v0 = __riscv_vle8_v_i8m4(cnProcBuf + i, vl);
    vint8m4_t v1 = __riscv_vle8_v_i8m4(cnProcBuf + byteOff + i, vl);
    vint8m4_t v2 = __riscv_vle8_v_i8m4(cnProcBuf + 2 * byteOff + i, vl);

    vint8m4_t a0 = __riscv_vmax_vv_i8m4(v0, __riscv_vneg_v_i8m4(v0, vl), vl);
    vint8m4_t a1 = __riscv_vmax_vv_i8m4(v1, __riscv_vneg_v_i8m4(v1, vl), vl);
    vint8m4_t a2 = __riscv_vmax_vv_i8m4(v2, __riscv_vneg_v_i8m4(v2, vl), vl);
    vint8m4_t vsgn = __riscv_vxor_vv_i8m4(__riscv_vxor_vv_i8m4(v0, v1, vl), v2, vl);

    vuint8m4_t u0 = __riscv_vreinterpret_v_i8m4_u8m4(a0);
    vuint8m4_t u1 = __riscv_vreinterpret_v_i8m4_u8m4(a1);
    vuint8m4_t u2 = __riscv_vreinterpret_v_i8m4_u8m4(a2);
    vuint8m4_t m1 = __riscv_vminu_vv_u8m4(u0, u1, vl);
    vuint8m4_t m2 = __riscv_vmaxu_vv_u8m4(u0, u1, vl);
    vuint8m4_t n1 = __riscv_vminu_vv_u8m4(m1, u2, vl);
    vuint8m4_t n2 = __riscv_vminu_vv_u8m4(m2, __riscv_vmaxu_vv_u8m4(m1, u2, vl), vl);
    vint8m4_t vmin1 = __riscv_vreinterpret_v_u8m4_i8m4(n1);
    vint8m4_t vmin2 = __riscv_vreinterpret_v_u8m4_i8m4(n2);

    nrLDPC_cn_emit_m4(cnProcBufRes + i, v0, vmin1, vmin2, vsgn, vl);
    nrLDPC_cn_emit_m4(cnProcBufRes + byteOff + i, v1, vmin1, vmin2, vsgn, vl);
    nrLDPC_cn_emit_m4(cnProcBufRes + 2 * byteOff + i, v2, vmin1, vmin2, vsgn, vl);
    i += (uint32_t)vl;
  }
}

static inline void nrLDPC_cnProc_group_deg4_rvv(int8_t *cnProcBuf,
                                               int8_t *cnProcBufRes,
                                               uint32_t nEl,
                                               uint32_t byteOff)
{
  for (uint32_t i = 0; i < nEl;) {
    size_t vl = __riscv_vsetvl_e8m4(nEl - i);
    vint8m4_t v0 = __riscv_vle8_v_i8m4(cnProcBuf + i, vl);
    vint8m4_t v1 = __riscv_vle8_v_i8m4(cnProcBuf + byteOff + i, vl);
    vint8m4_t v2 = __riscv_vle8_v_i8m4(cnProcBuf + 2 * byteOff + i, vl);
    vint8m4_t v3 = __riscv_vle8_v_i8m4(cnProcBuf + 3 * byteOff + i, vl);

    vint8m4_t a0 = __riscv_vmax_vv_i8m4(v0, __riscv_vneg_v_i8m4(v0, vl), vl);
    vint8m4_t a1 = __riscv_vmax_vv_i8m4(v1, __riscv_vneg_v_i8m4(v1, vl), vl);
    vint8m4_t a2 = __riscv_vmax_vv_i8m4(v2, __riscv_vneg_v_i8m4(v2, vl), vl);
    vint8m4_t a3 = __riscv_vmax_vv_i8m4(v3, __riscv_vneg_v_i8m4(v3, vl), vl);
    vint8m4_t vsgn = __riscv_vxor_vv_i8m4(
        __riscv_vxor_vv_i8m4(__riscv_vxor_vv_i8m4(v0, v1, vl), v2, vl), v3, vl);

    vuint8m4_t u0 = __riscv_vreinterpret_v_i8m4_u8m4(a0);
    vuint8m4_t u1 = __riscv_vreinterpret_v_i8m4_u8m4(a1);
    vuint8m4_t u2 = __riscv_vreinterpret_v_i8m4_u8m4(a2);
    vuint8m4_t u3 = __riscv_vreinterpret_v_i8m4_u8m4(a3);
    vuint8m4_t m1 = __riscv_vminu_vv_u8m4(u0, u1, vl);
    vuint8m4_t m2 = __riscv_vmaxu_vv_u8m4(u0, u1, vl);
    vuint8m4_t n1 = __riscv_vminu_vv_u8m4(m1, u2, vl);
    vuint8m4_t n2 = __riscv_vminu_vv_u8m4(m2, __riscv_vmaxu_vv_u8m4(m1, u2, vl), vl);
    m1 = n1;
    m2 = n2;
    n1 = __riscv_vminu_vv_u8m4(m1, u3, vl);
    n2 = __riscv_vminu_vv_u8m4(m2, __riscv_vmaxu_vv_u8m4(m1, u3, vl), vl);
    vint8m4_t vmin1 = __riscv_vreinterpret_v_u8m4_i8m4(n1);
    vint8m4_t vmin2 = __riscv_vreinterpret_v_u8m4_i8m4(n2);
    nrLDPC_cn_emit_m4(cnProcBufRes + i, v0, vmin1, vmin2, vsgn, vl);
    nrLDPC_cn_emit_m4(cnProcBufRes + byteOff + i, v1, vmin1, vmin2, vsgn, vl);
    nrLDPC_cn_emit_m4(cnProcBufRes + 2 * byteOff + i, v2, vmin1, vmin2, vsgn, vl);
    nrLDPC_cn_emit_m4(cnProcBufRes + 3 * byteOff + i, v3, vmin1, vmin2, vsgn, vl);
    i += (uint32_t)vl;
  }
}

static inline void nrLDPC_cnProc_group_2pass_rvv(int8_t *cnProcBuf,
                                                int8_t *cnProcBufRes,
                                                uint32_t numBN,
                                                uint32_t nEl,
                                                uint32_t byteOff)
{
  if (numBN == 3) {
    nrLDPC_cnProc_group_deg3_rvv(cnProcBuf, cnProcBufRes, nEl, byteOff);
    return;
  }
  if (numBN == 4) {
    nrLDPC_cnProc_group_deg4_rvv(cnProcBuf, cnProcBufRes, nEl, byteOff);
    return;
  }
  nrLDPC_cnProc_group_2pass_rvv_m4(cnProcBuf, cnProcBufRes, numBN, nEl, byteOff);
}

#endif /* NR_LDPC_CNPROC_RVV_H */
