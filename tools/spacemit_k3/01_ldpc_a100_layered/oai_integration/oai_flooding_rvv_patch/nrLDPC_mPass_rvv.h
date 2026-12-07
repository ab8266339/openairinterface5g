/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * RVV circular memcpy for SpacemiT K3 LDPC mPass.
 *
 * - Segment copy LMUL: X100 e8m2, A100 e8m4 (microbench).
 * - When Z <= e8m4 VLMAX (A100: 512 >= Z=384): one-vector
 *   vslidedown+vslideup rotate → single load/store (big win vs 2 segments).
 * - e8m8 onevec measured ~1.7× slower than e8m4 on A100 — do not use m8
 *   just to occupy all 1024b; m4 already issues full 128B lanes × LMUL.
 *
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */
#ifndef NR_LDPC_MPASS_RVV_H
#define NR_LDPC_MPASS_RVV_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <riscv_vector.h>

static inline int nrLDPC_rvv_is_a100(void)
{
  return __riscv_vsetvlmax_e8m1() >= 64;
}

static inline void nrLDPC_rvv_memcpy_i8_m2(int8_t *dst, const int8_t *src, uint32_t n)
{
  for (uint32_t i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e8m2(n - i);
    __riscv_vse8_v_i8m2(dst + i, __riscv_vle8_v_i8m2(src + i, vl), vl);
    i += (uint32_t)vl;
  }
}

static inline void nrLDPC_rvv_memcpy_i8_m4(int8_t *dst, const int8_t *src, uint32_t n)
{
  for (uint32_t i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e8m4(n - i);
    __riscv_vse8_v_i8m4(dst + i, __riscv_vle8_v_i8m4(src + i, vl), vl);
    i += (uint32_t)vl;
  }
}

static inline void nrLDPC_rvv_memcpy_i8(int8_t *dst, const int8_t *src, uint32_t n)
{
  if (n == 0)
    return;
  if (n < 8) {
    memcpy(dst, src, n);
    return;
  }
  if (nrLDPC_rvv_is_a100())
    nrLDPC_rvv_memcpy_i8_m4(dst, src, n);
  else
    nrLDPC_rvv_memcpy_i8_m2(dst, src, n);
}

/** Z fits in e8m4: rotate with slide (A100 path for Z=384). */
static inline void nrLDPC_circ_onevec_m4(int8_t *dst, const int8_t *src, uint16_t Z, uint16_t s)
{
  size_t vl = Z;
  vint8m4_t v = __riscv_vle8_v_i8m4(src, vl);
  if (s == 0 || s >= Z) {
    __riscv_vse8_v_i8m4(dst, v, vl);
    return;
  }
  vint8m4_t lo = __riscv_vslidedown_vx_i8m4(v, s, vl);
  vint8m4_t out = __riscv_vslideup_vx_i8m4(lo, v, (size_t)(Z - s), vl);
  __riscv_vse8_v_i8m4(dst, out, vl);
}

static inline void nrLDPC_inv_circ_onevec_m4(int8_t *dst, const int8_t *src, uint16_t Z, uint16_t s)
{
  size_t vl = Z;
  vint8m4_t v = __riscv_vle8_v_i8m4(src, vl);
  if (s == 0 || s >= Z) {
    __riscv_vse8_v_i8m4(dst, v, vl);
    return;
  }
  vint8m4_t lo = __riscv_vslidedown_vx_i8m4(v, (size_t)(Z - s), vl);
  vint8m4_t out = __riscv_vslideup_vx_i8m4(lo, v, s, vl);
  __riscv_vse8_v_i8m4(dst, out, vl);
}

static inline void *nrLDPC_circ_memcpy_rvv(int8_t *str1, const int8_t *str2, uint16_t Z, uint16_t cshift)
{
  if (Z > 0 && Z <= __riscv_vsetvlmax_e8m4()) {
    nrLDPC_circ_onevec_m4(str1, str2, Z, cshift);
    return str1;
  }
  if (cshift == 0 || cshift >= Z) {
    nrLDPC_rvv_memcpy_i8(str1, str2, Z);
    return str1;
  }
  uint16_t rem = (uint16_t)(Z - cshift);
  nrLDPC_rvv_memcpy_i8(str1, str2 + cshift, rem);
  nrLDPC_rvv_memcpy_i8(str1 + rem, str2, cshift);
  return str1;
}

static inline void *nrLDPC_inv_circ_memcpy_rvv(int8_t *str1, const int8_t *str2, uint16_t Z, uint16_t cshift)
{
  if (Z > 0 && Z <= __riscv_vsetvlmax_e8m4()) {
    nrLDPC_inv_circ_onevec_m4(str1, str2, Z, cshift);
    return str1;
  }
  if (cshift == 0 || cshift >= Z) {
    nrLDPC_rvv_memcpy_i8(str1, str2, Z);
    return str1;
  }
  uint16_t rem = (uint16_t)(Z - cshift);
  nrLDPC_rvv_memcpy_i8(str1 + cshift, str2, rem);
  nrLDPC_rvv_memcpy_i8(str1, str2 + rem, cshift);
  return str1;
}

#endif /* NR_LDPC_MPASS_RVV_H */
