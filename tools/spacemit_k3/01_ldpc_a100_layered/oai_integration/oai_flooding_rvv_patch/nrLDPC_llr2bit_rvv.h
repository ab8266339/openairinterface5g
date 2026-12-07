/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * Hard decision for SpacemiT K3.
 *
 * ldpctest uses outMode=BIT → nrLDPC_llr2bitPacked. Stock SIMDe
 * shuffle+movemask ≈46 µs (X100) / ≈476 µs (A100) for K=8448.
 *
 * Microbench (k3, 2026-11-12): vsm + vbrev8 is best on both clusters
 * when zvbb is enabled (A100 ≈1.9 µs, X100 ≈3.4 µs). Without zvbb,
 * A100 prefers vsm+scalar brev8 (≈5.8 µs); X100 prefers scalar pack.
 *
 * Packed byte i (TS 38.321 §6.1.1): bit7=a[8i] … bit0=a[8i+7].
 * vsm stores mask with bit0=lane0 → need byte bit-reverse to match.
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */
#ifndef NR_LDPC_LLR2BIT_RVV_H
#define NR_LDPC_LLR2BIT_RVV_H

#include <stdint.h>
#include <riscv_vector.h>

/** One bit per byte: out[i] = (llr[i] < 0) ? 1 : 0 */
static inline void nrLDPC_llr2bit_rvv(uint8_t *out, const int8_t *llrOut, uint16_t numLLR)
{
  for (uint32_t i = 0; i < numLLR;) {
    size_t vl = __riscv_vsetvl_e8m8(numLLR - i);
    vint8m8_t v = __riscv_vle8_v_i8m8(llrOut + i, vl);
    vint8m8_t bits = __riscv_vand_vx_i8m8(__riscv_vsra_vx_i8m8(v, 7, vl), 1, vl);
    __riscv_vse8_v_i8m8((int8_t *)(out + i), bits, vl);
    i += (uint32_t)vl;
  }
}

static inline uint8_t nrLDPC_brev8(uint8_t b)
{
  b = (uint8_t)(((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4));
  b = (uint8_t)(((b & 0xCCu) >> 2) | ((b & 0x33u) << 2));
  b = (uint8_t)(((b & 0xAAu) >> 1) | ((b & 0x55u) << 1));
  return b;
}

static inline void nrLDPC_llr2bitPacked_scalar(uint8_t *out, const int8_t *llrOut, uint16_t numLLR)
{
  const uint32_t M = (uint32_t)numLLR >> 3;
  const uint32_t Mr = (uint32_t)numLLR & 7u;
  for (uint32_t i = 0; i < M; i++) {
    const uint8_t *p = (const uint8_t *)(llrOut + (i << 3));
    out[i] = (uint8_t)(((p[0] >> 7) << 7) | ((p[1] >> 7) << 6) | ((p[2] >> 7) << 5) |
                       ((p[3] >> 7) << 4) | ((p[4] >> 7) << 3) | ((p[5] >> 7) << 2) |
                       ((p[6] >> 7) << 1) | (p[7] >> 7));
  }
  if (Mr) {
    const uint8_t *p = (const uint8_t *)(llrOut + (M << 3));
    uint8_t b = 0;
    for (uint32_t k = 0; k < Mr; k++)
      b |= (uint8_t)(p[k] >> 7) << (7 - k);
    out[M] = b;
  }
}

/** Mask-store pack: one vsm writes ceil(vl/8) bytes (bit0=lane0). */
static inline void nrLDPC_llr2bitPacked_vsm(uint8_t *out, const int8_t *llrOut, uint16_t numLLR)
{
  const uint32_t n = (uint32_t)numLLR & ~7u;
  const uint32_t Mr = (uint32_t)numLLR & 7u;
  uint32_t i = 0;
  for (; i < n;) {
    size_t vl = __riscv_vsetvl_e8m1(n - i);
    vl &= ~(size_t)7;
    if (vl == 0)
      break;
    vint8m1_t v = __riscv_vle8_v_i8m1(llrOut + i, vl);
    vbool8_t m = __riscv_vmslt_vx_i8m1_b8(v, 0, vl);
    uint8_t *dst = out + (i >> 3);
    __riscv_vsm_v_b8(dst, m, vl);
    const uint32_t nbytes = (uint32_t)(vl >> 3);
#if defined(__riscv_zvbb)
    size_t vl2 = __riscv_vsetvl_e8m1(nbytes);
    vuint8m1_t bytes = __riscv_vle8_v_u8m1(dst, vl2);
    bytes = __riscv_vbrev8_v_u8m1(bytes, vl2);
    __riscv_vse8_v_u8m1(dst, bytes, vl2);
#else
    for (uint32_t j = 0; j < nbytes; j++)
      dst[j] = nrLDPC_brev8(dst[j]);
#endif
    i += (uint32_t)vl;
  }
  if (Mr) {
    const uint8_t *p = (const uint8_t *)(llrOut + n);
    uint8_t b = 0;
    for (uint32_t k = 0; k < Mr; k++)
      b |= (uint8_t)(p[k] >> 7) << (7 - k);
    out[n >> 3] = b;
  }
}

static inline void nrLDPC_llr2bitPacked_rvv(uint8_t *out, const int8_t *llrOut, uint16_t numLLR)
{
#if defined(__riscv_zvbb)
  /* Both clusters: vsm+vbrev8 wins microbench. */
  nrLDPC_llr2bitPacked_vsm(out, llrOut, numLLR);
#else
  /* Without zvbb: A100 still wants vsm; X100 wants scalar. */
  if (__riscv_vsetvlmax_e8m1() >= 64)
    nrLDPC_llr2bitPacked_vsm(out, llrOut, numLLR);
  else
    nrLDPC_llr2bitPacked_scalar(out, llrOut, numLLR);
#endif
}

#endif /* NR_LDPC_LLR2BIT_RVV_H */
