/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "d4_zbc.c is scalar 64-bit Zbc/Zbb code (-march=rv64gc_zba_zbb_zbc_zbs)"
#endif

#include "d4_abi.h"
#include <string.h>

static inline uint64_t zbc_clmul(uint64_t a, uint64_t b) {
    uint64_t r;
    __asm__("clmul %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint64_t zbc_clmulh(uint64_t a, uint64_t b) {
    uint64_t r;
    __asm__("clmulh %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint64_t load_be64(const uint8_t *p) {
    uint64_t u;
    memcpy(&u, p, 8);
    return __builtin_bswap64(u); /* emits rev8 under Zbb */
}

/* Exact GF(2) Barrett reduction of 64-bit polynomial T(x) modulo CRC-24A P(x) */
static inline uint32_t barrett_reduce_64_to_24(uint64_t t, uint64_t mu64, uint64_t poly) {
    uint64_t t1 = t >> 24; /* deg <= 39 */
    uint64_t q_lo = zbc_clmul(t1, mu64);
    uint64_t q_hi = zbc_clmulh(t1, mu64);
    uint64_t q = (q_hi << 24) | (q_lo >> 40);
    uint64_t rem = t ^ zbc_clmul(q, poly);
    return (uint32_t)(rem & 0xFFFFFFULL);
}

/* 4-lane pipelined 32-byte scalar Zbc clmul/clmulh + Barrett reduction */
uint32_t d4_zbc_crc24a(const d4_crc24a_consts_t *c, const uint8_t *data, size_t len) {
    const uint64_t k256 = c->k256;
    const uint64_t k64  = c->k64;
    size_t pos = 0;

    if (len < 32) {
        return d4_scalar_crc24a_lut(c, data, len);
    }

    uint64_t a0 = load_be64(data + 0);
    uint64_t a1 = load_be64(data + 8);
    uint64_t a2 = load_be64(data + 16);
    uint64_t a3 = load_be64(data + 24);
    pos = 32;

    while (pos + 32 <= len) {
        uint64_t b0 = load_be64(data + pos + 0);
        uint64_t b1 = load_be64(data + pos + 8);
        uint64_t b2 = load_be64(data + pos + 16);
        uint64_t b3 = load_be64(data + pos + 24);

        uint64_t lo0 = zbc_clmul(a0, k256), hi0 = zbc_clmulh(a0, k256);
        uint64_t lo1 = zbc_clmul(a1, k256), hi1 = zbc_clmulh(a1, k256);
        uint64_t lo2 = zbc_clmul(a2, k256), hi2 = zbc_clmulh(a2, k256);
        uint64_t lo3 = zbc_clmul(a3, k256), hi3 = zbc_clmulh(a3, k256);

        a0 = b0 ^ lo0 ^ zbc_clmul(hi0, k64);
        a1 = b1 ^ lo1 ^ zbc_clmul(hi1, k64);
        a2 = b2 ^ lo2 ^ zbc_clmul(hi2, k64);
        a3 = b3 ^ lo3 ^ zbc_clmul(hi3, k64);
        pos += 32;
    }

    /* Fold 4 lanes to a single 64-bit polynomial aligned at x^24 */
    uint64_t f0 = zbc_clmul(a0, c->k_zbc4[0]) ^ zbc_clmul(zbc_clmulh(a0, c->k_zbc4[0]), k64);
    uint64_t f1 = zbc_clmul(a1, c->k_zbc4[1]) ^ zbc_clmul(zbc_clmulh(a1, c->k_zbc4[1]), k64);
    uint64_t f2 = zbc_clmul(a2, c->k_zbc4[2]) ^ zbc_clmul(zbc_clmulh(a2, c->k_zbc4[2]), k64);
    uint64_t f3 = zbc_clmul(a3, c->k_zbc4[3]) ^ zbc_clmul(zbc_clmulh(a3, c->k_zbc4[3]), k64);
    uint32_t crc = barrett_reduce_64_to_24(f0 ^ f1 ^ f2 ^ f3, c->mu64, c->poly);

    /* Any remaining tail bytes (< 32) */
    while (pos < len) {
        uint32_t idx = ((crc >> 16) ^ data[pos++]) & 0xFFu;
        crc = ((crc << 8) & 0xFFFFFFu) ^ c->lut[idx];
    }
    return crc;
}
