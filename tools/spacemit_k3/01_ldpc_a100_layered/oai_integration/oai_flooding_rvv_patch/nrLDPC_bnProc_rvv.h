/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * RVV BN for SpacemiT K3 — fused Pc+Proc per tile.
 *
 * VLEN pick (k3 microbench 2026-11-12):
 *   A100 (VLEN=1024): e8m4 + i16m8 widen ≈1.3× vs e8m2
 *   X100 (VLEN=256):  e8m2 best (m4 ≈ flat / slightly worse)
 * m8 compute loses to m4 on this microarch (RF / issue), so we do NOT
 * force e8m8 just to “fill” 1024b — m4 already uses 4×LMUL×128B lanes.
 *
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */
#ifndef NR_LDPC_BNPROC_RVV_H
#define NR_LDPC_BNPROC_RVV_H

#include <stdint.h>
#include <riscv_vector.h>
#include "nrLDPCdecoder_defs.h"
#include "nrLDPC_types.h"

static inline int nrLDPC_rvv_wide_core(void)
{
  return __riscv_vsetvlmax_e8m1() >= 64; /* A100 */
}

static inline void nrLDPC_bn_fused_tile_m2(int8_t *buf,
                                          int8_t *res,
                                          int8_t *llr,
                                          int8_t *qdst,
                                          uint32_t numCN,
                                          uint32_t nEl,
                                          uint32_t byteOff)
{
  for (uint32_t i = 0; i < nEl;) {
    size_t vl = __riscv_vsetvl_e8m2(nEl - i);
    vint16m4_t acc = __riscv_vwcvt_x_x_v_i16m4(__riscv_vle8_v_i8m2(buf + i, vl), vl);
    for (uint32_t k = 1; k < numCN; k++) {
      vint8m2_t vk = __riscv_vle8_v_i8m2(buf + (size_t)k * byteOff + i, vl);
      acc = __riscv_vadd_vv_i16m4(acc, __riscv_vwcvt_x_x_v_i16m4(vk, vl), vl);
    }
    acc = __riscv_vadd_vv_i16m4(
        acc, __riscv_vwcvt_x_x_v_i16m4(__riscv_vle8_v_i8m2(llr + i, vl), vl), vl);
    vint8m2_t vq = __riscv_vnclip_wx_i8m2(acc, 0, __RISCV_VXRM_RNU, vl);
    __riscv_vse8_v_i8m2(qdst + i, vq, vl);
    for (uint32_t k = 0; k < numCN; k++) {
      vint8m2_t vr = __riscv_vle8_v_i8m2(buf + (size_t)k * byteOff + i, vl);
      __riscv_vse8_v_i8m2(res + (size_t)k * byteOff + i, __riscv_vssub_vv_i8m2(vq, vr, vl), vl);
    }
    i += (uint32_t)vl;
  }
}

static inline void nrLDPC_bn_fused_tile_m4(int8_t *buf,
                                          int8_t *res,
                                          int8_t *llr,
                                          int8_t *qdst,
                                          uint32_t numCN,
                                          uint32_t nEl,
                                          uint32_t byteOff)
{
  for (uint32_t i = 0; i < nEl;) {
    size_t vl = __riscv_vsetvl_e8m4(nEl - i);
    vint16m8_t acc = __riscv_vwcvt_x_x_v_i16m8(__riscv_vle8_v_i8m4(buf + i, vl), vl);
    for (uint32_t k = 1; k < numCN; k++) {
      /* prefetch next edge plane while accumulating */
      if (k + 1 < numCN)
        __builtin_prefetch(buf + (size_t)(k + 1) * byteOff + i, 0, 3);
      vint8m4_t vk = __riscv_vle8_v_i8m4(buf + (size_t)k * byteOff + i, vl);
      acc = __riscv_vadd_vv_i16m8(acc, __riscv_vwcvt_x_x_v_i16m8(vk, vl), vl);
    }
    acc = __riscv_vadd_vv_i16m8(
        acc, __riscv_vwcvt_x_x_v_i16m8(__riscv_vle8_v_i8m4(llr + i, vl), vl), vl);
    vint8m4_t vq = __riscv_vnclip_wx_i8m4(acc, 0, __RISCV_VXRM_RNU, vl);
    __riscv_vse8_v_i8m4(qdst + i, vq, vl);
    for (uint32_t k = 0; k < numCN; k++) {
      if (k + 1 < numCN)
        __builtin_prefetch(buf + (size_t)(k + 1) * byteOff + i, 0, 3);
      vint8m4_t vr = __riscv_vle8_v_i8m4(buf + (size_t)k * byteOff + i, vl);
      __riscv_vse8_v_i8m4(res + (size_t)k * byteOff + i, __riscv_vssub_vv_i8m4(vq, vr, vl), vl);
    }
    i += (uint32_t)vl;
  }
}

static inline void nrLDPC_bnProcPc_rvv(t_nrLDPC_lut *p_lut,
                                       int8_t *bnProcBuf,
                                       int8_t *bnProcBufRes,
                                       int8_t *llrProcBuf,
                                       int8_t *llrRes,
                                       uint16_t Z)
{
  const uint8_t *lut_numBnInBnGroups = p_lut->numBnInBnGroups;
  const uint32_t *lut_startAddrBnGroups = p_lut->startAddrBnGroups;
  const uint16_t *lut_startAddrBnGroupsLlr = p_lut->startAddrBnGroupsLlr;
  uint8_t idxBnGroup = 0;
  const int wide = nrLDPC_rvv_wide_core();

  for (uint32_t grp = 0; grp < NR_LDPC_NUM_BN_GROUPS_BG1_R13; grp++) {
    uint32_t numBN = lut_numBnInBnGroups[grp];
    if (numBN == 0)
      continue;
    uint32_t numCN = grp + 1;
    uint32_t bnStart = lut_startAddrBnGroups[idxBnGroup];
    uint32_t llrStart = lut_startAddrBnGroupsLlr[idxBnGroup];
    idxBnGroup++;

    uint32_t nEl = numBN * Z;
    uint32_t byteOff = numBN * NR_LDPC_ZMAX;
    int8_t *buf = &bnProcBuf[bnStart];
    int8_t *res = &bnProcBufRes[bnStart];
    int8_t *llr = &llrProcBuf[llrStart];
    int8_t *qdst = &llrRes[llrStart];

    if (wide)
      nrLDPC_bn_fused_tile_m4(buf, res, llr, qdst, numCN, nEl, byteOff);
    else
      nrLDPC_bn_fused_tile_m2(buf, res, llr, qdst, numCN, nEl, byteOff);
  }
}

static inline void nrLDPC_bnProc_rvv(t_nrLDPC_lut *p_lut,
                                     int8_t *bnProcBuf,
                                     int8_t *bnProcBufRes,
                                     int8_t *llrRes,
                                     uint16_t Z)
{
  (void)p_lut;
  (void)bnProcBuf;
  (void)bnProcBufRes;
  (void)llrRes;
  (void)Z;
}

#endif /* NR_LDPC_BNPROC_RVV_H */
