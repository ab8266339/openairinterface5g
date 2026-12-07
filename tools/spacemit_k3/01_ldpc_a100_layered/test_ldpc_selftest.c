/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * Self-contained correctness & bit-exactness test for A100 VLEN=1024 layered BG1 LDPC
 * (mirrored 2Z aligned workspace + 1-CB across Z={32,64,128,224,384} + Z=32 K_pack=4 + Z=64 K_pack=2).
 *
 * Uses standard 128-byte aligned heap buffers (no /dev/tcm required), so it runs both on
 * SpacemiT K3 A100 cores and under QEMU RVV 1.0 (vlen=1024, zvbb=true).
 */
#define _GNU_SOURCE
#include "../common_oran_vec.h"
#include "d5_ldpc_abi.h"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int nbytes = nbits >> 3;
    memset(out, 0, (size_t)nbytes);
    for (int i = 0; i < nbits; i++) {
        if (bits[i]) out[i >> 3] |= (uint8_t)(1u << (7 - (i & 7)));
    }
}

static int test_1cb_all(const d5_ldpc_ops_t *n1024, const d5_ldpc_ops_t *vla) {
    const int zs[] = {32, 64, 128, 224, 384};
    const int iter_caps[] = {5, 10, 20};
    const int n_seeds = 3;
    int total_cases = 0;

    for (size_t iz = 0; iz < sizeof(zs) / sizeof(zs[0]); iz++) {
        int z = zs[iz];
        d5_ldpc_plan_t plan;
        if (d5_ldpc_plan_init(&plan, z, 1) != 0) {
            fprintf(stderr, "FAIL: d5_ldpc_plan_init(z=%d, k_pack=1)\n", z);
            return 1;
        }
        size_t wbytes = d5_work_bytes(plan.z_tot);
        uint8_t *m_sc = aligned_alloc(128, (wbytes + 127u) & ~127u);
        uint8_t *m_vl = aligned_alloc(128, (wbytes + 127u) & ~127u);
        uint8_t *m_n1 = aligned_alloc(128, (wbytes + 127u) & ~127u);
        d5_ldpc_work_t w_sc, w_vl, w_n1;
        d5_bind_work_mem(&w_sc, plan.z_tot, m_sc);
        d5_bind_work_mem(&w_vl, plan.z_tot, m_vl);
        d5_bind_work_mem(&w_n1, plan.z_tot, m_n1);

        int msg_bits_n = 22 * z;
        int msg_bytes = msg_bits_n >> 3;
        uint8_t *msg_gold = malloc((size_t)msg_bits_n);
        uint8_t *code_gold = malloc((size_t)(68 * z));
        int8_t  *llr = malloc((size_t)(68 * z));
        uint8_t *gold_packed = malloc((size_t)msg_bytes);
        uint8_t *out_sc = malloc((size_t)msg_bytes);
        uint8_t *out_vl = malloc((size_t)msg_bytes);
        uint8_t *out_n1 = malloc((size_t)msg_bytes);
        uint8_t *hard_msg = malloc((size_t)msg_bits_n);
        uint8_t *hard_code = malloc((size_t)(68 * z));

        for (int s = 0; s < n_seeds; s++) {
            uint64_t seed = 0x20261203ULL ^ ((uint64_t)z << 16) ^ ((uint64_t)s << 32);
            f64_gen_bg1_test_cb(z, seed, msg_gold, code_gold, llr);
            if (f64_bg1_check_syndrome(z, code_gold) != 0) {
                fprintf(stderr, "FAIL: encoder syndrome nonzero z=%d seed=%d\n", z, s);
                return 1;
            }
            pack_bits_msb(msg_gold, msg_bits_n, gold_packed);

            for (size_t ii = 0; ii < sizeof(iter_caps) / sizeof(iter_caps[0]); ii++) {
                int iters = iter_caps[ii];
                memset(out_sc, 0x5a, (size_t)msg_bytes);
                memset(out_vl, 0xa5, (size_t)msg_bytes);
                memset(out_n1, 0x3c, (size_t)msg_bytes);

                if (d5_scalar_decode_1cb(&plan, &w_sc, llr, iters, out_sc) != 0 ||
                    vla->decode_1cb(&plan, &w_vl, llr, iters, out_vl) != 0 ||
                    n1024->decode_1cb(&plan, &w_n1, llr, iters, out_n1) != 0) {
                    fprintf(stderr, "FAIL: decode_1cb returned error z=%d s=%d I=%d\n", z, s, iters);
                    return 1;
                }
                if (memcmp(out_sc, gold_packed, (size_t)msg_bytes) != 0) {
                    fprintf(stderr, "FAIL: scalar bit error z=%d s=%d I=%d\n", z, s, iters);
                    return 1;
                }
                if (memcmp(out_vl, out_sc, (size_t)msg_bytes) != 0) {
                    fprintf(stderr, "FAIL: VLA != scalar z=%d s=%d I=%d\n", z, s, iters);
                    return 1;
                }
                if (memcmp(out_n1, out_sc, (size_t)msg_bytes) != 0) {
                    fprintf(stderr, "FAIL: N1024 != scalar z=%d s=%d I=%d\n", z, s, iters);
                    return 1;
                }
                d5_extract_hard_code_1cb(&plan, &w_n1, hard_msg, hard_code);
                if (f64_bg1_check_syndrome(z, hard_code) != 0) {
                    fprintf(stderr, "FAIL: N1024 decoded syndrome nonzero z=%d s=%d I=%d\n", z, s, iters);
                    return 1;
                }
                total_cases++;
            }
        }
        free(m_sc); free(m_vl); free(m_n1);
        free(msg_gold); free(code_gold); free(llr);
        free(gold_packed); free(out_sc); free(out_vl); free(out_n1);
        free(hard_msg); free(hard_code);
    }
    printf("[LDPC 1-CB] PASS: %d cases across Z={32,64,128,224,384}, I={5,10,20} (0 syndrome, 0 bit errors, N1024==VLA==Scalar bit-exact)\n",
           total_cases);
    return 0;
}

static int test_kpack(const d5_ldpc_ops_t *n1024, int z_base, int k_pack) {
    d5_ldpc_plan_t plan_kp, plan_1;
    if (d5_ldpc_plan_init(&plan_kp, z_base, k_pack) != 0 ||
        d5_ldpc_plan_init(&plan_1, z_base, 1) != 0) {
        fprintf(stderr, "FAIL: plan_init z=%d k_pack=%d\n", z_base, k_pack);
        return 1;
    }
    size_t wb_kp = d5_work_bytes(plan_kp.z_tot);
    size_t wb_1  = d5_work_bytes(plan_1.z_tot);
    uint8_t *m_kp = aligned_alloc(128, (wb_kp + 127u) & ~127u);
    uint8_t *m_1  = aligned_alloc(128, (wb_1 + 127u) & ~127u);
    d5_ldpc_work_t w_kp, w_1;
    d5_bind_work_mem(&w_kp, plan_kp.z_tot, m_kp);
    d5_bind_work_mem(&w_1,  plan_1.z_tot,  m_1);

    int msg_bits_n = 22 * z_base;
    int msg_bytes  = msg_bits_n >> 3;
    const int iter_caps[] = {5, 20};
    int cases = 0;

    for (size_t ii = 0; ii < sizeof(iter_caps) / sizeof(iter_caps[0]); ii++) {
        int iters = iter_caps[ii];
        for (int batch = 0; batch < 3; batch++) {
            uint8_t *msg_gold[4], *code_gold[4], *gold_pk[4], *sc_pk[4], *kp_pk[4];
            int8_t  *llr_arr[4];
            const int8_t *llr_ptrs[4];
            uint8_t *out_ptrs[4];

            for (int c = 0; c < k_pack; c++) {
                msg_gold[c]  = malloc((size_t)msg_bits_n);
                code_gold[c] = malloc((size_t)(68 * z_base));
                llr_arr[c]   = malloc((size_t)(68 * z_base));
                gold_pk[c]   = malloc((size_t)msg_bytes);
                sc_pk[c]     = malloc((size_t)msg_bytes);
                kp_pk[c]     = malloc((size_t)msg_bytes);

                uint64_t seed = 0x2026120399ULL ^ ((uint64_t)z_base << 24) ^ ((uint64_t)batch << 16) ^ ((uint64_t)c << 8);
                f64_gen_bg1_test_cb(z_base, seed, msg_gold[c], code_gold[c], llr_arr[c]);
                pack_bits_msb(msg_gold[c], msg_bits_n, gold_pk[c]);
                if (d5_scalar_decode_1cb(&plan_1, &w_1, llr_arr[c], iters, sc_pk[c]) != 0) {
                    fprintf(stderr, "FAIL: scalar ref kpack z=%d\n", z_base);
                    return 1;
                }
                llr_ptrs[c] = llr_arr[c];
                out_ptrs[c] = kp_pk[c];
                memset(kp_pk[c], 0xee, (size_t)msg_bytes);
            }

            if (n1024->decode_kpack(&plan_kp, &w_kp, llr_ptrs, iters, out_ptrs) != 0) {
                fprintf(stderr, "FAIL: decode_kpack returned error z=%d k_pack=%d I=%d\n", z_base, k_pack, iters);
                return 1;
            }

            uint8_t *hard_msg = malloc((size_t)msg_bits_n);
            uint8_t *hard_code = malloc((size_t)(68 * z_base));
            for (int c = 0; c < k_pack; c++) {
                if (memcmp(kp_pk[c], gold_pk[c], (size_t)msg_bytes) != 0 ||
                    memcmp(kp_pk[c], sc_pk[c], (size_t)msg_bytes) != 0) {
                    fprintf(stderr, "FAIL: kpack mismatch z=%d k_pack=%d cb=%d I=%d\n", z_base, k_pack, c, iters);
                    return 1;
                }
                d5_extract_hard_code_kpack(&plan_kp, &w_kp, c, hard_msg, hard_code);
                if (f64_bg1_check_syndrome(z_base, hard_code) != 0) {
                    fprintf(stderr, "FAIL: kpack syndrome nonzero z=%d k_pack=%d cb=%d I=%d\n", z_base, k_pack, c, iters);
                    return 1;
                }
                free(msg_gold[c]); free(code_gold[c]); free(llr_arr[c]);
                free(gold_pk[c]); free(sc_pk[c]); free(kp_pk[c]);
            }
            free(hard_msg); free(hard_code);
            cases++;
        }
    }
    free(m_kp); free(m_1);
    printf("[LDPC Multi-CB K_pack=%d Z=%d] PASS: %d batches (%d independent CBs, I={5,20}, 0 syndrome, 0 bit errors, bit-exact vs scalar)\n",
           k_pack, z_base, cases, cases * k_pack);
    return 0;
}

int main(void) {
    int (*fill_n1024)(d5_ldpc_ops_t *) = (int (*)(d5_ldpc_ops_t *))load_sym("./libd5_ldpc_n1024.so", "d5_n1024_fill_ops");
    int (*fill_vla)(d5_ldpc_ops_t *)   = (int (*)(d5_ldpc_ops_t *))load_sym("./libd5_ldpc_vla.so",   "d5_vla_fill_ops");
    d5_ldpc_ops_t n1024, vla;
    if (fill_n1024(&n1024) != 0 || fill_vla(&vla) != 0) {
        fprintf(stderr, "FAIL: fill_ops failed\n");
        return 2;
    }
    if (test_1cb_all(&n1024, &vla) != 0) return 1;
    if (test_kpack(&n1024, 32, 4) != 0) return 1;
    if (test_kpack(&n1024, 64, 2) != 0) return 1;
    puts("SELFTEST 01_LDPC_A100_LAYERED PASS");
    return 0;
}
