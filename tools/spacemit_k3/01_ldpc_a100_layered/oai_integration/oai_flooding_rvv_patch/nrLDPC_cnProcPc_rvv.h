/*
 * RVV parity-check (cnProcPc) for SpacemiT K3.
 * Semantics: for each CN, XOR of sign bits of sat8(cnIn + cnOut) over all BNs
 * must be 0; return non-zero as soon as any CN fails.
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */
#ifndef NR_LDPC_CNPROCPC_RVV_H
#define NR_LDPC_CNPROCPC_RVV_H

#include <stdint.h>
#include <riscv_vector.h>
#include "nrLDPCdecoder_defs.h"
#include "nrLDPC_types.h"

static inline uint32_t nrLDPC_cnProcPc_group_rvv(const int8_t *cnProcBuf,
                                                const int8_t *cnProcBufRes,
                                                uint32_t numBN,
                                                uint32_t nEl,
                                                uint32_t byteOff)
{
  for (uint32_t i = 0; i < nEl;) {
    size_t vl = __riscv_vsetvl_e8m1(nEl - i);
    vuint8m1_t xor_signs = __riscv_vmv_v_x_u8m1(0, vl);

    for (uint32_t k = 0; k < numBN; k++) {
      const int8_t *pk = cnProcBuf + (size_t)k * byteOff + i;
      const int8_t *pr = cnProcBufRes + (size_t)k * byteOff + i;
      vint8m1_t a = __riscv_vle8_v_i8m1(pk, vl);
      vint8m1_t b = __riscv_vle8_v_i8m1(pr, vl);
      vint8m1_t s = __riscv_vsadd_vv_i8m1(a, b, vl);
      /* sign bit as 0x00 / 0xFF then use as GF(2) via XOR of MSB-only masks */
      vbool8_t neg = __riscv_vmslt_vx_i8m1_b8(s, 0, vl);
      vuint8m1_t bit = __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, neg, vl);
      xor_signs = __riscv_vxor_vv_u8m1(xor_signs, bit, vl);
    }

    /* any lane with xor_signs != 0 fails */
    vbool8_t fail = __riscv_vmsne_vx_u8m1_b8(xor_signs, 0, vl);
    if (__riscv_vcpop_m_b8(fail, vl) != 0)
      return 1;

    i += (uint32_t)vl;
  }
  return 0;
}

static inline uint32_t nrLDPC_cnProcPc_BG1_rvv(t_nrLDPC_lut *p_lut,
                                               int8_t *cnProcBuf,
                                               int8_t *cnProcBufRes,
                                               uint16_t Z)
{
  const uint8_t *lut_numCnInCnGroups = p_lut->numCnInCnGroups;
  const uint32_t *lut_startAddrCnGroups = p_lut->startAddrCnGroups;
  static const uint8_t numBN_per_group[9] = {3, 4, 5, 6, 7, 8, 9, 10, 19};

  for (int grp = 0; grp < 9; grp++) {
    if (lut_numCnInCnGroups[grp] == 0)
      continue;
    uint32_t nEl = (uint32_t)lut_numCnInCnGroups[grp] * Z;
    uint32_t byteOff = lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX;
    uint32_t r = nrLDPC_cnProcPc_group_rvv(
        &cnProcBuf[lut_startAddrCnGroups[grp]],
        &cnProcBufRes[lut_startAddrCnGroups[grp]],
        numBN_per_group[grp],
        nEl,
        byteOff);
    if (r)
      return r;
  }
  return 0;
}

static inline uint32_t nrLDPC_cnProcPc_BG2_rvv(t_nrLDPC_lut *p_lut,
                                               int8_t *cnProcBuf,
                                               int8_t *cnProcBufRes,
                                               uint16_t Z)
{
  const uint8_t *lut_numCnInCnGroups = p_lut->numCnInCnGroups;
  const uint32_t *lut_startAddrCnGroups = p_lut->startAddrCnGroups;
  static const uint8_t numBN_per_group[6] = {3, 4, 5, 6, 8, 10};

  for (int grp = 0; grp < 6; grp++) {
    if (lut_numCnInCnGroups[grp] == 0)
      continue;
    uint32_t nEl = (uint32_t)lut_numCnInCnGroups[grp] * Z;
    uint32_t byteOff = lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX;
    uint32_t r = nrLDPC_cnProcPc_group_rvv(
        &cnProcBuf[lut_startAddrCnGroups[grp]],
        &cnProcBufRes[lut_startAddrCnGroups[grp]],
        numBN_per_group[grp],
        nEl,
        byteOff);
    if (r)
      return r;
  }
  return 0;
}

#endif /* NR_LDPC_CNPROCPC_RVV_H */
