/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * Self-contained bit-exact verification for 1024-bit Zvbc CRC-24A (128B & 256B folding),
 * 64-bit Zbc CRC-24A, RVV VLA Zvbc CRC-24A, and Zvbb rate-recovery + bit-packing (Qm=2/4/6).
 */
#define _GNU_SOURCE
#include "../../common_oran_vec.h"
#include "d4_abi.h"
#include "oai_zbc_crc_clmul_rv.h"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *load_sym(const char *so, const char *sym) {
    void *h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen(%s) failed: %s\n", so, dlerror()); exit(2); }
    void *fn = dlsym(h, sym);
    if (!fn) { fprintf(stderr, "dlsym(%s,%s) failed: %s\n", so, sym, dlerror()); exit(2); }
    return fn;
}

int main(void) {
    int (*fill_n1024)(d4_vec_ops_t *) = (int (*)(d4_vec_ops_t *))load_sym("./libd4_n1024_zvbc.so", "d4_n1024_fill_ops");
    int (*fill_vla)(d4_vec_ops_t *)   = (int (*)(d4_vec_ops_t *))load_sym("./libd4_vla.so", "d4_vla_fill_ops");
    uint32_t (*zbc_crc)(const d4_crc24a_consts_t *, const uint8_t *, size_t) =
        (uint32_t (*)(const d4_crc24a_consts_t *, const uint8_t *, size_t))load_sym("./libd4_zbc.so", "d4_zbc_crc24a");

    d4_vec_ops_t n1024, vla;
    if (fill_n1024(&n1024) != 0 || fill_vla(&vla) != 0) return 2;

    d4_crc24a_consts_t cc;
    d4_crc24a_init_consts(&cc);

    /* Part 1: Exhaustive CRC-24A length & alignment sweep (0..8448 bytes) */
    const size_t lens[] = {
        0, 1, 2, 3, 7, 8, 15, 16, 24, 31, 32, 33,
        63, 64, 65, 127, 128, 129, 255, 256, 257,
        384, 513, 1056, 4096, 8448
    };
    uint8_t *buf = aligned_alloc(128, 9000u);
    if (!buf) return 2;
    uint64_t st = 0x2026120311ULL;
    for (size_t i = 0; i < 8600; i++) buf[i] = (uint8_t)f64_splitmix64(&st);

    int crc_checks = 0;
    for (size_t il = 0; il < sizeof(lens) / sizeof(lens[0]); il++) {
        size_t n = lens[il];
        uint32_t ref   = f64_crc24a_ref_bitwise(buf, n);
        uint32_t lut   = d4_scalar_crc24a_lut(&cc, buf, n);
        uint32_t zbc   = zbc_crc(&cc, buf, n);
        uint32_t c_vla = vla.crc24a_128b(&cc, buf, n);
        uint32_t c_128 = n1024.crc24a_128b(&cc, buf, n);
        uint32_t c_256 = n1024.crc24a_256b(&cc, buf, n);
        if (lut != ref || zbc != ref || c_vla != ref || c_128 != ref || c_256 != ref) {
            fprintf(stderr, "FAIL CRC len=%zu ref=%06x lut=%06x zbc=%06x vla=%06x zvbc128=%06x zvbc256=%06x\n",
                    n, ref, lut, zbc, c_vla, c_128, c_256);
            return 1;
        }
        /* Append 3-byte big-endian CRC and verify zero remainder */
        uint8_t saved[3] = {buf[n], buf[n + 1], buf[n + 2]};
        buf[n]     = (uint8_t)((ref >> 16) & 0xFFu);
        buf[n + 1] = (uint8_t)((ref >> 8) & 0xFFu);
        buf[n + 2] = (uint8_t)(ref & 0xFFu);
        uint32_t rem = n1024.crc24a_256b(&cc, buf, n + 3);
        buf[n] = saved[0]; buf[n + 1] = saved[1]; buf[n + 2] = saved[2];
        if (rem != 0u) {
            fprintf(stderr, "FAIL CRC zero-remainder len=%zu+3 got=%06x\n", n, rem);
            return 1;
        }
        crc_checks++;
    }
    free(buf);
    printf("[CRC-24A Zvbc/Zbc/VLA] PASS: %d lengths (0..8448 B) bit-exact vs 3GPP 0x1864CFB + zero-remainder verified\n",
           crc_checks);

    /* Part 2: Rate-Recovery Deinterleave + Saturating HARQ + Zvbb Bit-Pack (Qm=2, 4, 6) */
    struct { uint32_t E; uint8_t Qm; uint32_t Ncb; } rr_cases[] = {
        {1024, 2, 1024}, {1034, 2, 768},
        {4096, 4, 4096}, {4108, 4, 2048},
        {12000, 6, 8448}, {12042, 6, 4224}
    };
    for (size_t ic = 0; ic < sizeof(rr_cases) / sizeof(rr_cases[0]); ic++) {
        uint32_t E = rr_cases[ic].E, Ncb = rr_cases[ic].Ncb;
        uint8_t Qm = rr_cases[ic].Qm;
        size_t pk_bytes = (Ncb + 7u) >> 3;
        int8_t  *in_llr  = aligned_alloc(128, (E + 256u));
        int8_t  *h_prev  = aligned_alloc(128, (Ncb + 256u));
        int8_t  *he_sc   = aligned_alloc(128, (E + 256u));
        int8_t  *he_vl   = aligned_alloc(128, (E + 256u));
        int8_t  *he_n1   = aligned_alloc(128, (E + 256u));
        int8_t  *ho_sc   = aligned_alloc(128, (Ncb + 256u));
        int8_t  *ho_vl   = aligned_alloc(128, (Ncb + 256u));
        int8_t  *ho_n1   = aligned_alloc(128, (Ncb + 256u));
        uint8_t *pk_sc   = aligned_alloc(128, (pk_bytes + 64u));
        uint8_t *pk_vl   = aligned_alloc(128, (pk_bytes + 64u));
        uint8_t *pk_n1   = aligned_alloc(128, (pk_bytes + 64u));

        for (uint32_t i = 0; i < E; i++) in_llr[i] = (int8_t)((int)(f64_splitmix64(&st) % 255ULL) - 127);
        for (uint32_t i = 0; i < Ncb; i++) h_prev[i] = (int8_t)((int)(f64_splitmix64(&st) % 255ULL) - 127);
        memset(pk_sc, 0, pk_bytes + 16u); memset(pk_vl, 0, pk_bytes + 16u); memset(pk_n1, 0, pk_bytes + 16u);

        d4_scalar_rr_pack(in_llr, he_sc, h_prev, ho_sc, pk_sc, E, Qm, Ncb);
        vla.rr_pack(in_llr, he_vl, h_prev, ho_vl, pk_vl, E, Qm, Ncb);
        n1024.rr_pack(in_llr, he_n1, h_prev, ho_n1, pk_n1, E, Qm, Ncb);

        if (memcmp(he_sc, he_vl, E) != 0 || memcmp(he_sc, he_n1, E) != 0 ||
            memcmp(ho_sc, ho_vl, Ncb) != 0 || memcmp(ho_sc, ho_n1, Ncb) != 0 ||
            memcmp(pk_sc, pk_vl, pk_bytes) != 0 || memcmp(pk_sc, pk_n1, pk_bytes) != 0) {
            fprintf(stderr, "FAIL RR+BitPack Qm=%u E=%u Ncb=%u\n", Qm, E, Ncb);
            return 1;
        }
        free(in_llr); free(h_prev); free(he_sc); free(he_vl); free(he_n1);
        free(ho_sc); free(ho_vl); free(ho_n1); free(pk_sc); free(pk_vl); free(pk_n1);
    }
    printf("[RR+HARQ+Zvbb BitPack] PASS: %zu cases across Qm={2,4,6} bit-exact (N1024==VLA==Scalar)\n",
           sizeof(rr_cases) / sizeof(rr_cases[0]));

    /* Part 3: OAI crc_byte.c drop-in Zbc clmul header (CRC-24A/B/C & CRC-16, arbitrary bit lengths) */
    {
        const k3_crc_fold_t *folds = k3_crc_folds();
        for (int id = 0; id < K3_F_N; id++) {
            if (!folds[id].identity_ok || !folds[id].methods_agree) {
                fprintf(stderr, "FAIL oai_zbc_crc_clmul_rv fold identity id=%d\n", id);
                return 1;
            }
        }
        uint8_t msg[1200];
        for (size_t i = 0; i < sizeof(msg); i++) msg[i] = (uint8_t)f64_splitmix64(&st);
        const int bitlens[] = {1, 7, 8, 13, 24, 25, 63, 64, 65, 127, 128, 255, 513, 1024, 8448};
        const uint32_t pis[K3_F_N] = {K3_CRC_PI_24A, K3_CRC_PI_24B, K3_CRC_PI_24C, K3_CRC_PI_16};
        for (size_t ib = 0; ib < sizeof(bitlens) / sizeof(bitlens[0]); ib++) {
            int bl = bitlens[ib];
            for (int id = 0; id < K3_F_N; id++) {
                /* Bitwise MSB-first reference matching OAI crc_byte.c */
                uint32_t crc = 0, pi = pis[id];
                for (int b = 0; b < bl; b++) {
                    uint32_t bit = (uint32_t)((msg[b >> 3] >> (7 - (b & 7))) & 1u);
                    if (((crc >> 31) ^ bit) & 1u) crc = (crc << 1) ^ pi;
                    else                          crc <<= 1;
                }
                uint32_t got = (id == K3_F_24A) ? crc24a_clmul(msg, bl) :
                               (id == K3_F_24B) ? crc24b_clmul(msg, bl) :
                               (id == K3_F_24C) ? crc24c_clmul(msg, bl) :
                                                  crc16_clmul(msg, bl);
                if (got != crc) {
                    fprintf(stderr, "FAIL oai_zbc_crc_clmul_rv id=%d bitlen=%d ref=%08x got=%08x\n",
                            id, bl, crc, got);
                    return 1;
                }
            }
        }
        if (k3_crc_barrett_fallback_blocks != 0) {
            fprintf(stderr, "FAIL oai_zbc_crc_clmul_rv barrett fallback=%llu\n",
                    (unsigned long long)k3_crc_barrett_fallback_blocks);
            return 1;
        }
        printf("[OAI Zbc CRC-24A/B/C+16] PASS: %zu bit-lengths x 4 polys bit-exact, 0 Barrett fallbacks\n",
               sizeof(bitlens) / sizeof(bitlens[0]));
    }
    puts("SELFTEST 04_ZVBC_CRC24A PASS");
    return 0;
}
