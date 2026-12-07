/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * F65 Shared 3GPP TS 38.212 Multi-Segment TB + OAI-Exact AWGN Generator & Verifier
 *
 * Shared bit-for-bit by bler20_a100.c (A100 TCM layered BG1/BG2 + scalar reference)
 * and bler20_knopp.c (Raymond Knopp / OAI 1f4c54df8e baseline) so both decoders see
 * the EXACT SAME transport blocks, CRC-24A/24B, rate matching, and quantized AWGN LLRs.
 */
#ifndef F65_BLER20_COMMON_H
#define F65_BLER20_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#include "f64_3gpp_bg_tables.h"
#include "f64_3gpp_bg2_tables.h"

#define BLER20_CRC24A_POLY 0x1864CFBUL
#define BLER20_CRC24B_POLY 0x1800063UL
#define BLER20_PI          3.14159265358979323846

static inline uint64_t bler20_sm64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Uniform (0, 1] double for Box-Muller */
static inline double bler20_u01(uint64_t *st) {
    /* 53-bit mantissa in (0, 1] */
    uint64_t r = bler20_sm64(st) >> 11;
    return ((double)r + 1.0) * (1.0 / 9007199254740992.0);
}

/* Fast byte-table 3GPP CRC-24 (MSB-first, init=0, width=24) */
static uint32_t g_crc24a_tab[256];
static uint32_t g_crc24b_tab[256];
static int g_crc_inited = 0;

static inline uint32_t bler20_crc24_bitwise(const uint8_t *data, size_t nbytes, uint32_t poly) {
    uint32_t crc = 0;
    for (size_t i = 0; i < nbytes; i++) {
        crc ^= ((uint32_t)data[i]) << 16;
        for (int b = 0; b < 8; b++) {
            crc <<= 1;
            if (crc & 0x1000000UL) crc ^= poly;
        }
    }
    return crc & 0xFFFFFFUL;
}

static inline void bler20_crc_init(void) {
    if (g_crc_inited) return;
    for (int i = 0; i < 256; i++) {
        uint8_t b = (uint8_t)i;
        g_crc24a_tab[i] = bler20_crc24_bitwise(&b, 1, BLER20_CRC24A_POLY);
        g_crc24b_tab[i] = bler20_crc24_bitwise(&b, 1, BLER20_CRC24B_POLY);
    }
    /* Self-check table vs bitwise */
    const uint8_t tv[5] = {0x12, 0x34, 0x56, 0x78, 0x9A};
    uint32_t ca = 0, cb = 0;
    for (int i = 0; i < 5; i++) {
        ca = ((ca << 8) ^ g_crc24a_tab[((ca >> 16) ^ tv[i]) & 0xFFu]) & 0xFFFFFFu;
        cb = ((cb << 8) ^ g_crc24b_tab[((cb >> 16) ^ tv[i]) & 0xFFu]) & 0xFFFFFFu;
    }
    if (ca != bler20_crc24_bitwise(tv, 5, BLER20_CRC24A_POLY) ||
        cb != bler20_crc24_bitwise(tv, 5, BLER20_CRC24B_POLY)) {
        fprintf(stderr, "FATAL: CRC24 table mismatch\n");
        abort();
    }
    g_crc_inited = 1;
}

static inline uint32_t bler20_crc24a(const uint8_t *data, size_t nbytes) {
    uint32_t crc = 0;
    for (size_t i = 0; i < nbytes; i++)
        crc = ((crc << 8) ^ g_crc24a_tab[((crc >> 16) ^ data[i]) & 0xFFu]) & 0xFFFFFFu;
    return crc;
}

static inline uint32_t bler20_crc24b(const uint8_t *data, size_t nbytes) {
    uint32_t crc = 0;
    for (size_t i = 0; i < nbytes; i++)
        crc = ((crc << 8) ^ g_crc24b_tab[((crc >> 16) ^ data[i]) & 0xFFu]) & 0xFFFFFFu;
    return crc;
}

static inline void bler20_unpack_msb(const uint8_t *bytes, int nbits, uint8_t *bits) {
    for (int i = 0; i < nbits; i++)
        bits[i] = (uint8_t)((bytes[i >> 3] >> (7 - (i & 7))) & 1u);
}

static inline void bler20_pack_msb(const uint8_t *bits, int nbits, uint8_t *bytes) {
    int nb = (nbits + 7) >> 3;
    memset(bytes, 0, (size_t)nb);
    for (int i = 0; i < nbits; i++)
        if (bits[i]) bytes[i >> 3] |= (uint8_t)(1u << (7 - (i & 7)));
}

/* Exact OAI ldpctest.c 8-bit LLR quantizer, clamped to [-127, +127] */
static inline int8_t bler20_quantize8(double D, double x) {
    double q = floor(x / D);
    if (q > 127.0) q = 127.0;
    if (q < -127.0) q = -127.0;
    return (int8_t)q;
}

typedef struct {
    const char *name;
    int bg;          /* 1 or 2 */
    int z;           /* lifting size */
    int k_pack;      /* 1 for normal, 4 for Z=32 K_pack=4 */
    int C;           /* number of CB segments per TB: 1, 4, or 8 */
    int kprime;      /* K' bits per CB (multiple of 8, <= Kb*Z); F = Kb*Z - K' filler bits */
    int r_num;       /* nominal code rate numerator */
    int r_den;       /* nominal code rate denominator */
    int oai_r_code;  /* OAI decParams.R: 13 (1/3), 15 (1/5), 23 (2/3) */
    int n_snr;
    double ebno_db[10];
    int run_knopp;   /* 1 if comparable with Knopp 1f4c54df8e (Z=384) */
    int run_es0_i20; /* 1 to also run fixed 20-iter (es=0) oscillation check */
} bler20_case_t;

static const bler20_case_t BLER20_CASES[] = {
    /* 1. BG1 Z=384 R=1/3 C=1 (no filler) */
    { "BG1_Z384_R13_C1", 1, 384, 1, 1, 8448, 1, 3, 13, 9,
      { 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00 }, 1, 0 },
    /* 2. BG1 Z=384 R=1/3 C=4 multi-segment TB (F=48 filler bits/CB + CRC-24A + 4xCRC-24B) */
    { "BG1_Z384_R13_C4", 1, 384, 1, 4, 8400, 1, 3, 13, 9,
      { 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00 }, 1, 1 },
    /* 3. BG1 Z=384 R=1/3 C=8 large 67kb multi-segment TB (CRC-24A + 8xCRC-24B) */
    { "BG1_Z384_R13_C8", 1, 384, 1, 8, 8448, 1, 3, 13, 8,
      { 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00 }, 0, 1 },
    /* 4. BG1 Z=384 R=2/3 C=4 high-rate multi-segment TB (truncated parity + F=48) */
    { "BG1_Z384_R23_C4", 1, 384, 1, 4, 8400, 2, 3, 23, 9,
      { 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00 }, 1, 1 },
    /* 5. BG2 Z=384 R=1/5 C=1 (no filler) */
    { "BG2_Z384_R15_C1", 2, 384, 1, 1, 3840, 1, 5, 15, 9,
      { -0.25, 0.00, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50 }, 1, 0 },
    /* 6. BG2 Z=384 R=1/5 C=4 multi-segment TB (F=48 filler bits/CB + CRC-24A + 4xCRC-24B) */
    { "BG2_Z384_R15_C4", 2, 384, 1, 4, 3792, 1, 5, 15, 9,
      { -0.25, 0.00, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50 }, 1, 1 },
    /* 7. BG2 Z=384 R=1/3 C=4 rate-matched multi-segment TB (truncated parity + F=48) */
    { "BG2_Z384_R13_C4", 2, 384, 1, 4, 3792, 1, 3, 13, 8,
      { 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50 }, 1, 1 },
    /* 8. BG2 Z=32 K_pack=4 C=4 sub-tile multi-CB packed TB */
    { "BG2_Z32_KP4_C4",  2,  32, 4, 4,  320, 1, 5, 15, 8,
      { -0.50, 0.00, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00 }, 0, 1 },
    /* 9. BG1 Z=32 K_pack=4 C=4 sub-tile multi-CB packed TB */
    { "BG1_Z32_KP4_C4",  1,  32, 4, 4,  704, 1, 3, 13, 8,
      { 0.00, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50 }, 0, 0 },
};

#define BLER20_NUM_CASES ((int)(sizeof(BLER20_CASES) / sizeof(BLER20_CASES[0])))

static inline int bler20_kb(const bler20_case_t *c) { return (c->bg == 1) ? 22 : 10; }
static inline int bler20_cols(const bler20_case_t *c) { return (c->bg == 1) ? 68 : 52; }

/* Compute active end index in mother codeword [0 .. cols*Z] for rate matching */
static inline int bler20_tx_end_colbits(const bler20_case_t *c, double *r_eff_out) {
    int kb = bler20_kb(c);
    int cols = bler20_cols(c);
    int K = kb * c->z;
    int F = K - c->kprime;
    int E = (int)llround((double)c->kprime * (double)c->r_den / (double)c->r_num);
    int max_e = (cols - 2) * c->z - F;
    if (E > max_e) E = max_e;
    /* Transmitted indices in [2*Z .. tx_end): skips [kprime .. K-1] filler bits */
    int tx_end = 2 * c->z + F + E;
    if (tx_end > cols * c->z) tx_end = cols * c->z;
    if (r_eff_out) *r_eff_out = (double)c->kprime / (double)E;
    return tx_end;
}

typedef struct {
    int C;
    int K;
    int Kprime;
    int F;
    int tb_bytes;       /* A/8 */
    int b_bytes;        /* (A+24)/8 */
    int cb_bytes;       /* K'/8 */
    int seg_payload_b;  /* (C==1) ? b_bytes : (cb_bytes - 3) */
    uint8_t tb_gold[8 * 1056];          /* A/8 + 3 bytes (TB + CRC-24A) */
    uint8_t cb_gold[8][1056];           /* per-CB gold bytes (K'/8, MSB-first) */
    int8_t  cb_llr[8][68 * 384];        /* per-CB quantized LLRs (cols*Z) */
} bler20_tb_t;

/*
 * Deterministically generate 1 multi-segment TB (TB payload + CRC-24A -> C CBs + CRC-24B + filler
 * -> 3GPP BG1/BG2 encode -> puncturing/rate-matching -> Box-Muller AWGN -> OAI 8-bit LLR).
 */
static inline void bler20_gen_tb(const bler20_case_t *cs, int case_idx, int snr_idx,
                                 int seed_idx, int tb_idx, bler20_tb_t *tb) {
    bler20_crc_init();
    int kb = bler20_kb(cs);
    int cols = bler20_cols(cs);
    int z = cs->z;
    int K = kb * z;
    int Kp = cs->kprime;
    int F = K - Kp;
    int cb_b = Kp >> 3;
    int seg_b = (cs->C == 1) ? cb_b : (cb_b - 3);
    int b_b = cs->C * seg_b;
    int tb_b = b_b - 3;

    tb->C = cs->C;
    tb->K = K;
    tb->Kprime = Kp;
    tb->F = F;
    tb->tb_bytes = tb_b;
    tb->b_bytes = b_b;
    tb->cb_bytes = cb_b;
    tb->seg_payload_b = seg_b;

    /* Unique independent seed per (case, snr, seed, tb) */
    uint64_t st = 0xF65B20261203ULL
                ^ ((uint64_t)(case_idx + 1) * 0x9E3779B97F4A7C15ULL)
                ^ ((uint64_t)(snr_idx  + 1) * 0xBF58476D1CE4E5B9ULL)
                ^ ((uint64_t)(seed_idx + 1) * 0x94D049BB133111EBULL)
                ^ ((uint64_t)(tb_idx   + 1) * 0xD6E8FEB86659FD93ULL);

    /* 1. Random TB payload A bits + 3GPP CRC-24A */
    for (int i = 0; i < tb_b; i++)
        tb->tb_gold[i] = (uint8_t)(bler20_sm64(&st) & 0xFFu);
    uint32_t crc_a = bler20_crc24a(tb->tb_gold, (size_t)tb_b);
    tb->tb_gold[tb_b + 0] = (uint8_t)((crc_a >> 16) & 0xFFu);
    tb->tb_gold[tb_b + 1] = (uint8_t)((crc_a >>  8) & 0xFFu);
    tb->tb_gold[tb_b + 2] = (uint8_t)( crc_a        & 0xFFu);

    /* 2. Channel parameters (OAI ldpctest exact sigma & quantize8bit) */
    double r_eff = 0.0;
    int tx_end = bler20_tx_end_colbits(cs, &r_eff);
    double ebno_lin = pow(10.0, cs->ebno_db[snr_idx] / 10.0);
    double esno_lin = ebno_lin * r_eff;
    double sigma = 1.0 / sqrt(2.0 * esno_lin);
    double qstep = sigma / 16.0; /* exact OAI sigma / 4.0 / 4.0 */

    uint8_t msg_bits[22 * 384];
    uint8_t code_bits[68 * 384];

    for (int c = 0; c < cs->C; c++) {
        memcpy(tb->cb_gold[c], tb->tb_gold + c * seg_b, (size_t)seg_b);
        if (cs->C > 1) {
            uint32_t crc_b = bler20_crc24b(tb->cb_gold[c], (size_t)seg_b);
            tb->cb_gold[c][seg_b + 0] = (uint8_t)((crc_b >> 16) & 0xFFu);
            tb->cb_gold[c][seg_b + 1] = (uint8_t)((crc_b >>  8) & 0xFFu);
            tb->cb_gold[c][seg_b + 2] = (uint8_t)( crc_b        & 0xFFu);
        }
        /* Unpack K' bits + F=0 filler bits */
        bler20_unpack_msb(tb->cb_gold[c], Kp, msg_bits);
        if (F > 0) memset(msg_bits + Kp, 0, (size_t)F);

        if (cs->bg == 1)
            f64_bg1_encode_bits(z, msg_bits, code_bits);
        else
            f64_bg2_encode_bits(z, msg_bits, code_bits);

        int8_t *llr = tb->cb_llr[c];
        memset(llr, 0, (size_t)(cols * z));
        int has_spare = 0;
        double spare = 0.0;
        for (int i = 2 * z; i < tx_end; i++) {
            if (i >= Kp && i < K) {
                llr[i] = 127; /* Known filler bit (0) */
                continue;
            }
            double g;
            if (has_spare) {
                g = spare;
                has_spare = 0;
            } else {
                double u1 = bler20_u01(&st);
                double u2 = bler20_u01(&st);
                double mag = sqrt(-2.0 * log(u1));
                double ang = 2.0 * BLER20_PI * u2;
                g = mag * cos(ang);
                spare = mag * sin(ang);
                has_spare = 1;
            }
            double sym = code_bits[i] ? -1.0 : 1.0;
            llr[i] = bler20_quantize8(qstep, sym + sigma * g);
        }
        /* Ensure filler region is +127 even if tx_end <= K (impossible here, safe guard) */
        for (int i = Kp; i < K; i++) llr[i] = 127;
    }
}

typedef struct {
    int cb_errs;
    int tb_err;
    int all_cb_crc_ok;
    int tb_crc_ok;
    int false_pos_crc;
} bler20_tb_check_t;

static inline bler20_tb_check_t bler20_check_tb(const bler20_tb_t *tb, uint8_t dec_cb[8][1056]) {
    bler20_tb_check_t r = {0, 0, 1, 0, 0};
    uint8_t reasm[8 * 1056];
    for (int c = 0; c < tb->C; c++) {
        if (memcmp(dec_cb[c], tb->cb_gold[c], (size_t)tb->cb_bytes) != 0)
            r.cb_errs++;
        if (tb->C > 1) {
            uint32_t calc = bler20_crc24b(dec_cb[c], (size_t)tb->seg_payload_b);
            uint32_t rx   = ((uint32_t)dec_cb[c][tb->seg_payload_b + 0] << 16) |
                            ((uint32_t)dec_cb[c][tb->seg_payload_b + 1] <<  8) |
                            ((uint32_t)dec_cb[c][tb->seg_payload_b + 2]);
            if (calc != rx) r.all_cb_crc_ok = 0;
        }
        memcpy(reasm + c * tb->seg_payload_b, dec_cb[c], (size_t)tb->seg_payload_b);
    }
    uint32_t calc_a = bler20_crc24a(reasm, (size_t)tb->tb_bytes);
    uint32_t rx_a   = ((uint32_t)reasm[tb->tb_bytes + 0] << 16) |
                      ((uint32_t)reasm[tb->tb_bytes + 1] <<  8) |
                      ((uint32_t)reasm[tb->tb_bytes + 2]);
    r.tb_crc_ok = (calc_a == rx_a) ? 1 : 0;
    r.tb_err = (memcmp(reasm, tb->tb_gold, (size_t)tb->b_bytes) != 0) ? 1 : 0;
    if (r.tb_err && r.all_cb_crc_ok && r.tb_crc_ok) r.false_pos_crc = 1;
    return r;
}

#endif /* F65_BLER20_COMMON_H */
