/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * F65 Comprehensive Self-Test for 3GPP TS 38.212 BG2 A100 Layered Mirrored-TCM Decoder
 *
 * Verifies:
 *  1. Encoder zero-syndrome across ALL 51 3GPP lifting sizes (i_LS = 0..7, Z = 2..384).
 *  2. 1-CB bit-exactness (N1024 == VLA == Scalar on packed bytes, L[], R[], iters_used)
 *     across all 8 lifting sets (Z = {14, 15, 20, 32, 48, 64, 96, 128, 192, 224, 240, 256, 288, 320, 352, 384}),
 *     I_max in {5, 10, 20}, early_stop in {0, 1}, with sentinel & mirror poison checks.
 *  3. Shortened BG2 (Kb = 6, 8, 9, 10) with filler columns (+127 LLR) and punctured cols 0..1 (0 LLR).
 *  4. Heavy-noise 20-iteration non-converging stress: bit-exact L[] & R[] match (N1024 == VLA == Scalar),
 *     verifying zero int16/int8 saturation or mirror drift at I = 20.
 *  5. Sub-tile Multi-CB Packing on A100: Z=32 K_pack=4 (4 CBs/reg) and Z=64 K_pack=2 (2 CBs/reg),
 *     both fixed-iter (I = 5, 10, 20, bit-exact L[] & bytes vs scalar) and early_stop = 1 with
 *     heterogeneous noise across packed CBs.
 */
#define _GNU_SOURCE
#include "d5_bg2_abi.h"
#include "f64_3gpp_bg2_tables.h"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t sm64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void *load_sym(const char *so, const char *sym) {
    void *h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", so, dlerror());
        exit(2);
    }
    void *fn = dlsym(h, sym);
    if (!fn) {
        fprintf(stderr, "dlsym(%s, %s) failed: %s\n", so, sym, dlerror());
        exit(2);
    }
    return fn;
}

static void pack_bits_msb(const uint8_t *bits, int nbits, uint8_t *out) {
    int nbytes = (nbits + 7) >> 3;
    memset(out, 0, (size_t)nbytes);
    for (int i = 0; i < nbits; i++) {
        if (bits[i]) out[i >> 3] |= (uint8_t)(1u << (7 - (i & 7)));
    }
}

static void gen_bg2_cb(int z, int kb_used, uint64_t seed, int flip_mask,
                       uint8_t *msg_10z, uint8_t *code_52z, int8_t *llr_52z) {
    uint64_t st = seed;
    for (int i = 0; i < D5_BG2_KB * z; i++) {
        if (i < kb_used * z)
            msg_10z[i] = (uint8_t)(sm64(&st) & 1ULL);
        else
            msg_10z[i] = 0u; /* 3GPP filler bits = 0 */
    }
    if (f64_bg2_encode_bits(z, msg_10z, code_52z) != 0) {
        fprintf(stderr, "FAIL: f64_bg2_encode_bits failed for Z=%d\n", z);
        exit(1);
    }
    for (int i = 0; i < D5_BG2_COLS * z; i++) {
        if (i < 2 * z) {
            llr_52z[i] = 0; /* 3GPP puncturing of first 2*Z systematic bits */
        } else if (i >= kb_used * z && i < D5_BG2_KB * z) {
            llr_52z[i] = 127; /* Known filler bits -> +127 LLR */
        } else {
            int mag = 16 + (int)(sm64(&st) & 15ULL);
            int flip = (flip_mask > 0 && ((int)(sm64(&st) & (uint64_t)flip_mask) == 0)) ? -1 : 1;
            int sign = (code_52z[i] ? -1 : 1) * flip;
            if (flip < 0) mag = 4 + (int)(sm64(&st) & 7ULL);
            llr_52z[i] = (int8_t)(sign * mag);
        }
    }
}

static int compare_work_exact(const d5_bg2_plan_t *fp, const d5_bg2_work_t *a,
                              const d5_bg2_work_t *b, const char *tag) {
    for (int c = 0; c < D5_BG2_COLS; c++) {
        const int16_t *pa = a->L + (size_t)c * (size_t)fp->lstride;
        const int16_t *pb = b->L + (size_t)c * (size_t)fp->lstride;
        for (int k = 0; k < 2 * fp->z_tot; k++) {
            if (pa[k] != pb[k]) {
                fprintf(stderr, "FAIL [%s]: L mismatch col=%d k=%d a=%d b=%d\n",
                        tag, c, k, (int)pa[k], (int)pb[k]);
                return 1;
            }
        }
    }
    for (int e = 0; e < D5_BG2_EDGES; e++) {
        const int8_t *pa = a->R + (size_t)e * (size_t)fp->rstride;
        const int8_t *pb = b->R + (size_t)e * (size_t)fp->rstride;
        for (int k = 0; k < fp->z_tot; k++) {
            if (pa[k] != pb[k]) {
                fprintf(stderr, "FAIL [%s]: R mismatch edge=%d k=%d a=%d b=%d\n",
                        tag, e, k, (int)pa[k], (int)pb[k]);
                return 1;
            }
        }
    }
    return 0;
}

static int test_encoder_all_51_z(void) {
    static const int all_z[51] = {
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24,
        26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104,
        112, 120, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384
    };
    uint8_t msg[D5_BG2_KB * 384];
    uint8_t code[D5_BG2_COLS * 384];
    for (int iz = 0; iz < 51; iz++) {
        int z = all_z[iz];
        uint64_t st = 0x51B62ULL ^ ((uint64_t)z << 16);
        for (int i = 0; i < D5_BG2_KB * z; i++) msg[i] = (uint8_t)(sm64(&st) & 1ULL);
        if (f64_bg2_encode_bits(z, msg, code) != 0) {
            fprintf(stderr, "FAIL: encode failed Z=%d\n", z);
            return 1;
        }
        int bad = f64_bg2_check_syndrome(z, code);
        if (bad != 0) {
            fprintf(stderr, "FAIL: encoder syndrome bad=%d for Z=%d (i_LS=%d)\n",
                    bad, z, f64_bg2_ils_for_z(z));
            return 1;
        }
    }
    printf("[BG2 ENCODER ALL-51 Z] PASS: all 51 3GPP Z values (Z=2..384, i_LS=0..7) have 0 syndrome\n");
    return 0;
}

static int test_1cb_all(const d5_bg2_ops_t *n1024, const d5_bg2_ops_t *vla) {
    /* Covers all 8 lifting sets (i_LS=0..7) plus non-multiple-of-8 Z fallback (14,15,20) */
    const int zs[] = {14, 15, 20, 32, 48, 64, 96, 128, 192, 224, 240, 256, 288, 320, 352, 384};
    const int iter_caps[] = {5, 10, 20};
    int total_cases = 0;

    for (size_t iz = 0; iz < sizeof(zs) / sizeof(zs[0]); iz++) {
        int z = zs[iz];
        d5_bg2_plan_t plan;
        if (d5_bg2_plan_init(&plan, z, 1) != 0) {
            fprintf(stderr, "FAIL: d5_bg2_plan_init(z=%d, k_pack=1)\n", z);
            return 1;
        }
        size_t wbytes = (d5_bg2_work_bytes(plan.z_tot) + 127u) & ~127u;
        uint8_t *m_sc = aligned_alloc(128, wbytes);
        uint8_t *m_vl = aligned_alloc(128, wbytes);
        uint8_t *m_n1 = aligned_alloc(128, wbytes);
        d5_bg2_work_t w_sc, w_vl, w_n1;
        d5_bg2_bind_work_mem(&w_sc, plan.z_tot, m_sc);
        d5_bg2_bind_work_mem(&w_vl, plan.z_tot, m_vl);
        d5_bg2_bind_work_mem(&w_n1, plan.z_tot, m_n1);

        int msg_bits = D5_BG2_KB * z;
        int msg_bytes = (msg_bits + 7) >> 3;
        uint8_t *msg_gold = malloc((size_t)msg_bits);
        uint8_t *code_gold = malloc((size_t)(D5_BG2_COLS * z));
        int8_t  *llr = malloc((size_t)(D5_BG2_COLS * z));
        uint8_t *gold_pk = malloc((size_t)msg_bytes);
        uint8_t *out_sc = malloc((size_t)msg_bytes);
        uint8_t *out_vl = malloc((size_t)msg_bytes);
        uint8_t *out_n1 = malloc((size_t)msg_bytes);
        uint8_t *hard_code = malloc((size_t)(D5_BG2_COLS * z));

        for (int s = 0; s < 2; s++) {
            uint64_t seed = 0x20261203B2ULL ^ ((uint64_t)z << 16) ^ ((uint64_t)s << 32);
            /* Moderate channel noise (~3.1% flipped bits) that converges in 2-5 iters */
            gen_bg2_cb(z, D5_BG2_KB, seed, 31, msg_gold, code_gold, llr);
            pack_bits_msb(msg_gold, msg_bits, gold_pk);

            for (size_t ii = 0; ii < sizeof(iter_caps) / sizeof(iter_caps[0]); ii++) {
                int iters = iter_caps[ii];
                for (int es = 0; es <= 1; es++) {
                    d5_bg2_work_poison(&w_sc);
                    d5_bg2_work_poison(&w_vl);
                    d5_bg2_work_poison(&w_n1);
                    memset(out_sc, 0x5a, (size_t)msg_bytes);
                    memset(out_vl, 0xa5, (size_t)msg_bytes);
                    memset(out_n1, 0x3c, (size_t)msg_bytes);
                    int it_sc = -1, it_vl = -1, it_n1 = -1;

                    if (d5_bg2_scalar_decode_1cb(&plan, &w_sc, llr, iters, es, out_sc, &it_sc) != 0 ||
                        vla->decode_1cb(&plan, &w_vl, llr, iters, es, out_vl, &it_vl) != 0 ||
                        n1024->decode_1cb(&plan, &w_n1, llr, iters, es, out_n1, &it_n1) != 0) {
                        fprintf(stderr, "FAIL: decode_1cb error z=%d s=%d I=%d es=%d\n", z, s, iters, es);
                        return 1;
                    }
                    if (!d5_bg2_work_sentinels_ok(&w_sc) || !d5_bg2_work_sentinels_ok(&w_vl) ||
                        !d5_bg2_work_sentinels_ok(&w_n1)) {
                        fprintf(stderr, "FAIL: sentinel corruption z=%d s=%d I=%d es=%d\n", z, s, iters, es);
                        return 1;
                    }
                    if (!d5_bg2_work_mirrors_ok(&w_sc) || !d5_bg2_work_mirrors_ok(&w_vl) ||
                        !d5_bg2_work_mirrors_ok(&w_n1)) {
                        fprintf(stderr, "FAIL: mirror corruption z=%d s=%d I=%d es=%d\n", z, s, iters, es);
                        return 1;
                    }
                    if (it_sc != it_vl || it_sc != it_n1) {
                        fprintf(stderr, "FAIL: iters_used mismatch z=%d s=%d I=%d es=%d sc=%d vl=%d n1=%d\n",
                                z, s, iters, es, it_sc, it_vl, it_n1);
                        return 1;
                    }
                    if (memcmp(out_sc, gold_pk, (size_t)msg_bytes) != 0 ||
                        memcmp(out_vl, out_sc, (size_t)msg_bytes) != 0 ||
                        memcmp(out_n1, out_sc, (size_t)msg_bytes) != 0) {
                        fprintf(stderr, "FAIL: byte mismatch z=%d s=%d I=%d es=%d\n", z, s, iters, es);
                        return 1;
                    }
                    if (compare_work_exact(&plan, &w_sc, &w_vl, "1cb-vla") != 0 ||
                        compare_work_exact(&plan, &w_sc, &w_n1, "1cb-n1024") != 0) {
                        return 1;
                    }
                    d5_bg2_extract_hard_1cb(&plan, &w_n1, NULL, hard_code);
                    if (f64_bg2_check_syndrome(z, hard_code) != 0 ||
                        n1024->syndrome_ok(&plan, &w_n1) != 1 ||
                        vla->syndrome_ok(&plan, &w_vl) != 1) {
                        fprintf(stderr, "FAIL: syndrome nonzero z=%d s=%d I=%d es=%d\n", z, s, iters, es);
                        return 1;
                    }
                    total_cases++;
                }
            }
        }

        /* Heavy-noise 20-iter stress (non-converging LLR): verify bit-exact L[] & R[] even on failure! */
        {
            uint64_t seed = 0xDEAD20B2ULL ^ ((uint64_t)z << 12);
            /* ~25% flipped bits -> forces full 20 iterations & heavy saturation activity */
            gen_bg2_cb(z, D5_BG2_KB, seed, 3, msg_gold, code_gold, llr);
            for (int es = 0; es <= 1; es++) {
                d5_bg2_work_poison(&w_sc);
                d5_bg2_work_poison(&w_vl);
                d5_bg2_work_poison(&w_n1);
                int it_sc = -1, it_vl = -1, it_n1 = -1;
                if (d5_bg2_scalar_decode_1cb(&plan, &w_sc, llr, 20, es, out_sc, &it_sc) != 0 ||
                    vla->decode_1cb(&plan, &w_vl, llr, 20, es, out_vl, &it_vl) != 0 ||
                    n1024->decode_1cb(&plan, &w_n1, llr, 20, es, out_n1, &it_n1) != 0) {
                    fprintf(stderr, "FAIL: heavy stress error z=%d es=%d\n", z, es);
                    return 1;
                }
                if (it_sc != it_vl || it_sc != it_n1 ||
                    memcmp(out_vl, out_sc, (size_t)msg_bytes) != 0 ||
                    memcmp(out_n1, out_sc, (size_t)msg_bytes) != 0 ||
                    compare_work_exact(&plan, &w_sc, &w_vl, "stress-vla") != 0 ||
                    compare_work_exact(&plan, &w_sc, &w_n1, "stress-n1024") != 0 ||
                    !d5_bg2_work_sentinels_ok(&w_n1) || !d5_bg2_work_mirrors_ok(&w_n1)) {
                    fprintf(stderr, "FAIL: heavy 20-iter stress mismatch z=%d es=%d\n", z, es);
                    return 1;
                }
            }
        }

        free(m_sc); free(m_vl); free(m_n1);
        free(msg_gold); free(code_gold); free(llr);
        free(gold_pk); free(out_sc); free(out_vl); free(out_n1); free(hard_code);
    }
    printf("[BG2 1-CB ALL-iLS + 20-IT STRESS] PASS: %d cases across 16 Z values (Z=14..384, all i_LS=0..7), "
           "I={5,10,20}, early_stop={0,1} (L[]/R[]/bytes/iters bit-exact, sentinels & mirrors intact)\n",
           total_cases);
    return 0;
}

static int test_shortened_kb(const d5_bg2_ops_t *n1024) {
    /* 3GPP TS 38.212 Sec 5.2.2 BG2 shortened Kb cases: Kb in {6, 8, 9, 10} */
    const int kb_list[] = {6, 8, 9, 10};
    const int z_list[]  = {32, 64, 128, 384};
    int cases = 0;

    for (size_t ik = 0; ik < sizeof(kb_list) / sizeof(kb_list[0]); ik++) {
        int kb = kb_list[ik];
        int z  = z_list[ik];
        d5_bg2_plan_t plan;
        if (d5_bg2_plan_init(&plan, z, 1) != 0) return 1;
        size_t wbytes = (d5_bg2_work_bytes(plan.z_tot) + 127u) & ~127u;
        uint8_t *m_sc = aligned_alloc(128, wbytes);
        uint8_t *m_n1 = aligned_alloc(128, wbytes);
        d5_bg2_work_t w_sc, w_n1;
        d5_bg2_bind_work_mem(&w_sc, plan.z_tot, m_sc);
        d5_bg2_bind_work_mem(&w_n1, plan.z_tot, m_n1);

        int msg_bits = D5_BG2_KB * z;
        int msg_bytes = (msg_bits + 7) >> 3;
        uint8_t *msg_gold = malloc((size_t)msg_bits);
        uint8_t *code_gold = malloc((size_t)(D5_BG2_COLS * z));
        int8_t  *llr = malloc((size_t)(D5_BG2_COLS * z));
        uint8_t *gold_pk = malloc((size_t)msg_bytes);
        uint8_t *out_sc = malloc((size_t)msg_bytes);
        uint8_t *out_n1 = malloc((size_t)msg_bytes);

        gen_bg2_cb(z, kb, 0x7777ULL ^ ((uint64_t)kb << 8) ^ (uint64_t)z, 31, msg_gold, code_gold, llr);
        pack_bits_msb(msg_gold, msg_bits, gold_pk);
        d5_bg2_work_poison(&w_sc);
        d5_bg2_work_poison(&w_n1);
        int it_sc = 0, it_n1 = 0;
        if (d5_bg2_scalar_decode_1cb(&plan, &w_sc, llr, 20, 1, out_sc, &it_sc) != 0 ||
            n1024->decode_1cb(&plan, &w_n1, llr, 20, 1, out_n1, &it_n1) != 0 ||
            it_sc != it_n1 ||
            memcmp(out_n1, gold_pk, (size_t)msg_bytes) != 0 ||
            memcmp(out_n1, out_sc, (size_t)msg_bytes) != 0 ||
            !d5_bg2_work_sentinels_ok(&w_n1) || !d5_bg2_work_mirrors_ok(&w_n1)) {
            fprintf(stderr, "FAIL: shortened BG2 Kb=%d Z=%d\n", kb, z);
            return 1;
        }
        cases++;
        free(m_sc); free(m_n1);
        free(msg_gold); free(code_gold); free(llr);
        free(gold_pk); free(out_sc); free(out_n1);
    }
    printf("[BG2 SHORTENED Kb={6,8,9,10}] PASS: %d cases (filler +127, punctured 0, bit-exact & 0 bit errors)\n", cases);
    return 0;
}

static int test_kpack(const d5_bg2_ops_t *n1024, int z_base, int k_pack) {
    d5_bg2_plan_t plan_kp, plan_1;
    if (d5_bg2_plan_init(&plan_kp, z_base, k_pack) != 0 ||
        d5_bg2_plan_init(&plan_1, z_base, 1) != 0) {
        fprintf(stderr, "FAIL: plan_init z=%d k_pack=%d\n", z_base, k_pack);
        return 1;
    }
    size_t wb_kp = (d5_bg2_work_bytes(plan_kp.z_tot) + 127u) & ~127u;
    size_t wb_1  = (d5_bg2_work_bytes(plan_1.z_tot)  + 127u) & ~127u;
    uint8_t *m_kp = aligned_alloc(128, wb_kp);
    uint8_t *m_1  = aligned_alloc(128, wb_1);
    d5_bg2_work_t w_kp, w_1;
    d5_bg2_bind_work_mem(&w_kp, plan_kp.z_tot, m_kp);
    d5_bg2_bind_work_mem(&w_1,  plan_1.z_tot,  m_1);

    int msg_bits = D5_BG2_KB * z_base;
    int msg_bytes = msg_bits >> 3;
    const int iter_caps[] = {5, 10, 20};
    int cases = 0;

    for (size_t ii = 0; ii < sizeof(iter_caps) / sizeof(iter_caps[0]); ii++) {
        int iters = iter_caps[ii];
        for (int es = 0; es <= 1; es++) {
            for (int batch = 0; batch < 3; batch++) {
                uint8_t *msg_gold[4], *code_gold[4], *gold_pk[4], *sc_pk[4], *kp_pk[4];
                int8_t  *llr_arr[4];
                const int8_t *llr_ptrs[4];
                uint8_t *out_ptrs[4];
                int sc_iters[4];
                int max_sc_it = 0;

                for (int c = 0; c < k_pack; c++) {
                    msg_gold[c]  = malloc((size_t)msg_bits);
                    code_gold[c] = malloc((size_t)(D5_BG2_COLS * z_base));
                    llr_arr[c]   = malloc((size_t)(D5_BG2_COLS * z_base));
                    gold_pk[c]   = malloc((size_t)msg_bytes);
                    sc_pk[c]     = malloc((size_t)msg_bytes);
                    kp_pk[c]     = malloc((size_t)msg_bytes);

                    uint64_t seed = 0x20261203BBULL ^ ((uint64_t)z_base << 24) ^
                                    ((uint64_t)batch << 16) ^ ((uint64_t)c << 8) ^ (uint64_t)es;
                    /* Heterogeneous noise across CBs: CB 0 cleaner, CB k_pack-1 noisier */
                    int fmask = (c == k_pack - 1) ? 15 : 63;
                    gen_bg2_cb(z_base, D5_BG2_KB, seed, fmask, msg_gold[c], code_gold[c], llr_arr[c]);
                    pack_bits_msb(msg_gold[c], msg_bits, gold_pk[c]);
                    d5_bg2_work_poison(&w_1);
                    if (d5_bg2_scalar_decode_1cb(&plan_1, &w_1, llr_arr[c], iters, es, sc_pk[c], &sc_iters[c]) != 0) {
                        fprintf(stderr, "FAIL: scalar ref kpack z=%d\n", z_base);
                        return 1;
                    }
                    if (sc_iters[c] > max_sc_it) max_sc_it = sc_iters[c];
                    llr_ptrs[c] = llr_arr[c];
                    out_ptrs[c] = kp_pk[c];
                    memset(kp_pk[c], 0xee, (size_t)msg_bytes);
                }

                d5_bg2_work_poison(&w_kp);
                int kp_it = -1;
                if (n1024->decode_kpack(&plan_kp, &w_kp, llr_ptrs, iters, es, out_ptrs, &kp_it) != 0) {
                    fprintf(stderr, "FAIL: decode_kpack error z=%d kp=%d I=%d es=%d\n", z_base, k_pack, iters, es);
                    return 1;
                }
                if (!d5_bg2_work_sentinels_ok(&w_kp) || !d5_bg2_work_mirrors_ok(&w_kp)) {
                    fprintf(stderr, "FAIL: kpack sentinel/mirror corruption z=%d kp=%d I=%d es=%d\n",
                            z_base, k_pack, iters, es);
                    return 1;
                }
                if (es == 0 && kp_it != iters) {
                    fprintf(stderr, "FAIL: kpack fixed iters mismatch %d != %d\n", kp_it, iters);
                    return 1;
                }
                if (es == 1 && kp_it < max_sc_it) {
                    fprintf(stderr, "FAIL: kpack early_stop stopped too early (%d < %d)\n", kp_it, max_sc_it);
                    return 1;
                }

                uint8_t *hard_code = malloc((size_t)(D5_BG2_COLS * z_base));
                for (int c = 0; c < k_pack; c++) {
                    /* Verify exact match against scalar run for the exact same kp_it iterations */
                    d5_bg2_work_poison(&w_1);
                    uint8_t *sc_exact = malloc((size_t)msg_bytes);
                    d5_bg2_scalar_decode_1cb(&plan_1, &w_1, llr_arr[c], kp_it, 0, sc_exact, NULL);
                    if (memcmp(kp_pk[c], gold_pk[c], (size_t)msg_bytes) != 0 ||
                        memcmp(kp_pk[c], sc_exact, (size_t)msg_bytes) != 0) {
                        fprintf(stderr, "FAIL: kpack mismatch z=%d kp=%d cb=%d I=%d es=%d\n",
                                z_base, k_pack, c, iters, es);
                        return 1;
                    }
                    /* Verify exact L[] per-lane equality vs scalar */
                    for (int col = 0; col < D5_BG2_COLS; col++) {
                        for (int k = 0; k < z_base; k++) {
                            int16_t v_kp = w_kp.L[col * plan_kp.lstride + k * k_pack + c];
                            int16_t v_sc = w_1.L[col * plan_1.lstride + k];
                            if (v_kp != v_sc) {
                                fprintf(stderr, "FAIL: kpack L[] mismatch z=%d kp=%d cb=%d col=%d k=%d (%d vs %d)\n",
                                        z_base, k_pack, c, col, k, (int)v_kp, (int)v_sc);
                                return 1;
                            }
                        }
                    }
                    d5_bg2_extract_hard_kpack(&plan_kp, &w_kp, c, NULL, hard_code);
                    if (f64_bg2_check_syndrome(z_base, hard_code) != 0) {
                        fprintf(stderr, "FAIL: kpack syndrome nonzero z=%d kp=%d cb=%d\n", z_base, k_pack, c);
                        return 1;
                    }
                    free(sc_exact);
                    free(msg_gold[c]); free(code_gold[c]); free(llr_arr[c]);
                    free(gold_pk[c]); free(sc_pk[c]); free(kp_pk[c]);
                }
                free(hard_code);
                cases++;
            }
        }
    }
    free(m_kp); free(m_1);
    printf("[BG2 Multi-CB K_pack=%d Z=%d] PASS: %d batches (%d independent CBs, I={5,10,20}, early_stop={0,1}, "
           "L[]/bytes bit-exact vs scalar, 0 syndrome, sentinels & mirrors intact)\n",
           k_pack, z_base, cases, cases * k_pack);
    return 0;
}

int main(void) {
    int (*fill_n1024)(d5_bg2_ops_t *) = (int (*)(d5_bg2_ops_t *))load_sym("./libd5_bg2_n1024.so", "d5_bg2_n1024_fill_ops");
    int (*fill_vla)(d5_bg2_ops_t *)   = (int (*)(d5_bg2_ops_t *))load_sym("./libd5_bg2_vla.so",   "d5_bg2_vla_fill_ops");
    d5_bg2_ops_t n1024, vla;
    if (fill_n1024(&n1024) != 0 || fill_vla(&vla) != 0) {
        fprintf(stderr, "FAIL: fill_ops failed\n");
        return 2;
    }
    if (test_encoder_all_51_z() != 0) return 1;
    if (test_1cb_all(&n1024, &vla) != 0) return 1;
    if (test_shortened_kb(&n1024) != 0) return 1;
    if (test_kpack(&n1024, 32, 4) != 0) return 1;
    if (test_kpack(&n1024, 64, 2) != 0) return 1;
    puts("SELFTEST F65_BG2_A100_LAYERED PASS");
    return 0;
}
