/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "d4_scalar.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include "d4_abi.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#define CRC24A_POLY 0x1864CFBUL

static uint32_t gf2_xpow_mod_crc24a(uint64_t exp) {
    uint32_t r = 1u; /* x^0 */
    for (uint64_t i = 0; i < exp; i++) {
        r <<= 1;
        if (r & 0x1000000u) r ^= (uint32_t)CRC24A_POLY;
    }
    return r & 0xFFFFFFu;
}

void d4_crc24a_init_consts(d4_crc24a_consts_t *c) {
    memset(c, 0, sizeof(*c));
    c->poly = CRC24A_POLY;
    c->k64   = gf2_xpow_mod_crc24a(64);
    c->k256  = gf2_xpow_mod_crc24a(256);
    c->k1024 = gf2_xpow_mod_crc24a(1024);
    c->k2048 = gf2_xpow_mod_crc24a(2048);
    c->k4096 = gf2_xpow_mod_crc24a(4096);

    for (int j = 0; j < 16; j++) {
        c->k_final16[j] = gf2_xpow_mod_crc24a((uint64_t)(64 * (15 - j) + 24));
    }
    for (int j = 0; j < 4; j++) {
        c->k_zbc4[j] = gf2_xpow_mod_crc24a((uint64_t)(64 * (3 - j) + 24));
    }

    /* Exact GF(2) division of x^64 by P(x): mu64 * P(x) ^ rem = x^64 */
    uint64_t mu = 0;
    uint64_t cur = 1ULL << 24;
    for (int k = 40; k >= 0; k--) {
        if (cur & (1ULL << 24)) {
            mu |= (1ULL << k);
            cur ^= (uint64_t)CRC24A_POLY;
        }
        if (k > 0) cur <<= 1;
    }
    if (cur != c->k64) {
        fprintf(stderr, "FATAL: Barrett mu64 remainder mismatch cur=0x%llx k64=0x%llx\n",
                (unsigned long long)cur, (unsigned long long)c->k64);
        abort();
    }
    c->mu64 = mu;

    /* Standard MSB-first 256-entry byte LUT */
    for (uint32_t b = 0; b < 256u; b++) {
        uint32_t crc = b << 16;
        for (int i = 0; i < 8; i++) {
            crc <<= 1;
            if (crc & 0x1000000u) crc ^= (uint32_t)CRC24A_POLY;
        }
        c->lut[b] = crc & 0xFFFFFFu;
    }
}

uint32_t d4_scalar_crc24a_lut(const d4_crc24a_consts_t *c, const uint8_t *data, size_t len) {
    uint32_t crc = 0;
    const uint32_t *lut = c->lut;
    for (size_t i = 0; i < len; i++) {
        uint32_t idx = ((crc >> 16) ^ data[i]) & 0xFFu;
        crc = ((crc << 8) & 0xFFFFFFu) ^ lut[idx];
    }
    return crc;
}

static inline int8_t sat_add_i8(int8_t a, int8_t b) {
    int s = (int)a + (int)b;
    if (s > 127) s = 127;
    if (s < -128) s = -128;
    return (int8_t)s;
}

void d4_scalar_rr_pack(const int8_t *llr_in, int8_t *harq_e,
                       const int8_t *harq_prev, int8_t *harq_out,
                       uint8_t *packed_bits, uint32_t E, uint8_t Qm, uint32_t Ncb) {
    uint32_t eqm = E / Qm;
    /* 1. 3GPP Bit Deinterleaving */
    for (uint32_t i = 0; i < eqm; i++) {
        for (uint8_t c = 0; c < Qm; c++) {
            harq_e[c * eqm + i] = llr_in[i * Qm + c];
        }
    }
    /* 2. Saturating int8 HARQ Rate Recovery into Ncb circular buffer (k0 = 0) */
    memcpy(harq_out, harq_prev, Ncb);
    uint32_t idx = 0;
    for (uint32_t k = 0; k < E; k++) {
        harq_out[idx] = sat_add_i8(harq_out[idx], harq_e[k]);
        idx++;
        if (idx == Ncb) idx = 0;
    }
    /* 3. MSB-first Hard-Decision Sign-Bit Packing (harq < 0 -> bit 1) */
    uint32_t nbytes = (Ncb + 7u) >> 3;
    memset(packed_bits, 0, nbytes);
    for (uint32_t k = 0; k < Ncb; k++) {
        if (harq_out[k] < 0) {
            packed_bits[k >> 3] |= (uint8_t)(1u << (7u - (k & 7u)));
        }
    }
}
