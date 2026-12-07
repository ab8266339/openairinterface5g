/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F64_D4_ABI_H
#define F64_D4_ABI_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    _Alignas(64) uint64_t k_final16[16]; /* x^(64*(15-j) + 24) mod P */
    uint64_t k_zbc4[4];                  /* x^(64*(3-j) + 24) mod P */
    uint64_t k64;                        /* x^64 mod P */
    uint64_t k256;                       /* x^256 mod P */
    uint64_t k1024;                      /* x^1024 mod P */
    uint64_t k2048;                      /* x^2048 mod P */
    uint64_t k4096;                      /* x^4096 mod P */
    uint64_t mu64;                       /* floor(x^64 / P) (deg 40) */
    uint64_t poly;                       /* 0x1864CFB */
    uint32_t lut[256];                   /* Byte-wise MSB-first CRC-24A LUT */
} d4_crc24a_consts_t;

void d4_crc24a_init_consts(d4_crc24a_consts_t *c);

typedef void (*d4_rr_pack_fn)(const int8_t *llr_in, int8_t *harq_e,
                              const int8_t *harq_prev, int8_t *harq_out,
                              uint8_t *packed_bits, uint32_t E, uint8_t Qm, uint32_t Ncb);

typedef uint32_t (*d4_crc24a_fn)(const d4_crc24a_consts_t *c, const uint8_t *data, size_t len);

void d4_scalar_rr_pack(const int8_t *llr_in, int8_t *harq_e,
                       const int8_t *harq_prev, int8_t *harq_out,
                       uint8_t *packed_bits, uint32_t E, uint8_t Qm, uint32_t Ncb);

uint32_t d4_scalar_crc24a_lut(const d4_crc24a_consts_t *c, const uint8_t *data, size_t len);

typedef struct {
    d4_rr_pack_fn rr_pack;
    d4_crc24a_fn  crc24a_128b;
    d4_crc24a_fn  crc24a_256b;
} d4_vec_ops_t;

#endif /* F64_D4_ABI_H */
