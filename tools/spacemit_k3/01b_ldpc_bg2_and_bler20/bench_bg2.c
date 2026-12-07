/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * F65 Live SpacemiT K3 Benchmark for 3GPP TS 38.212 BG2 Layered Mirrored-TCM Decoder
 *
 * Modes:
 *   --mode a100-tcm   (cpu 8..15, /dev/tcm, libd5_bg2_n1024.so, 1-CB + K_pack=4/2)
 *   --mode a100-dram  (cpu 8..15, DRAM,     libd5_bg2_n1024.so, 1-CB + K_pack=4/2)
 *   --mode x100-vla   (cpu 0..7,  DRAM,     libd5_bg2_vla.so,   1-CB)
 *
 * Strictly verifies 0 bit errors, 0 syndrome, intact sentinels & mirrors before reporting latency!
 */
#define _GNU_SOURCE
#include "k3_rt.h"
#include "d5_bg2_abi.h"
#include "f64_3gpp_bg2_tables.h"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *load_sym(const char *so, const char *sym) {
    void *h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen(%s) failed: %s\n", so, dlerror()); exit(2); }
    void *fn = dlsym(h, sym);
    if (!fn) { fprintf(stderr, "dlsym(%s, %s) failed: %s\n", so, sym, dlerror()); exit(2); }
    return fn;
}

static void pack_bits_msb(const uint8_t *bits, int nbits, uint8_t *out) {
    int nbytes = (nbits + 7) >> 3;
    memset(out, 0, (size_t)nbytes);
    for (int i = 0; i < nbits; i++)
        if (bits[i]) out[i >> 3] |= (uint8_t)(1u << (7 - (i & 7)));
}

static void gen_bg2_bench_cb(int z, uint64_t seed, uint8_t *msg_10z, uint8_t *code_52z, int8_t *llr_52z) {
    uint64_t st = seed;
    for (int i = 0; i < D5_BG2_KB * z; i++)
        msg_10z[i] = (uint8_t)(f64_splitmix64(&st) & 1ULL);
    f64_bg2_encode_bits(z, msg_10z, code_52z);
    for (int i = 0; i < D5_BG2_COLS * z; i++) {
        if (i < 2 * z) {
            llr_52z[i] = 0;
        } else {
            int mag = 16 + (int)(f64_splitmix64(&st) & 15ULL);
            int flip = ((f64_splitmix64(&st) & 63ULL) == 0) ? -1 : 1; /* ~1.56% flips */
            int sign = (code_52z[i] ? -1 : 1) * flip;
            if (flip < 0) mag = 4 + (int)(f64_splitmix64(&st) & 3ULL);
            llr_52z[i] = (int8_t)(sign * mag);
        }
    }
}

static void bench_one_1cb(const char *mode_name, const d5_bg2_ops_t *ops, uint8_t *work_mem,
                          int z, int max_iters, int early_stop, int warmup, int trials, FILE *csv) {
    d5_bg2_plan_t plan;
    if (d5_bg2_plan_init(&plan, z, 1) != 0) { fprintf(stderr, "plan_init fail Z=%d\n", z); exit(2); }
    d5_bg2_work_t w;
    d5_bg2_bind_work_mem(&w, plan.z_tot, work_mem);

    int msg_bits = D5_BG2_KB * z;
    int msg_bytes = (msg_bits + 7) >> 3;
    uint8_t *msg = malloc((size_t)msg_bits);
    uint8_t *code = malloc((size_t)(D5_BG2_COLS * z));
    int8_t  *llr = aligned_alloc(128, (((size_t)(D5_BG2_COLS * z)) + 127u) & ~127u);
    uint8_t *gold_pk = malloc((size_t)msg_bytes);
    uint8_t *out_pk = aligned_alloc(128, (((size_t)msg_bytes) + 127u) & ~127u);

    gen_bg2_bench_cb(z, 0x20261203B200ULL ^ (uint64_t)z, msg, code, llr);
    pack_bits_msb(msg, msg_bits, gold_pk);

    /* Verification gate before timing */
    d5_bg2_work_poison(&w);
    int it_used = 0;
    if (ops->decode_1cb(&plan, &w, llr, max_iters, early_stop, out_pk, &it_used) != 0 ||
        memcmp(out_pk, gold_pk, (size_t)msg_bytes) != 0 ||
        ops->syndrome_ok(&plan, &w) != 1 ||
        !d5_bg2_work_sentinels_ok(&w) || !d5_bg2_work_mirrors_ok(&w)) {
        fprintf(stderr, "FATAL: verification failed for mode=%s Z=%d I=%d es=%d\n",
                mode_name, z, max_iters, early_stop);
        exit(3);
    }

    for (int i = 0; i < warmup; i++)
        ops->decode_1cb(&plan, &w, llr, max_iters, early_stop, out_pk, &it_used);

    double *samples = malloc((size_t)trials * sizeof(double));
    for (int i = 0; i < trials; i++) {
        double t0 = f64_now_us();
        ops->decode_1cb(&plan, &w, llr, max_iters, early_stop, out_pk, &it_used);
        double t1 = f64_now_us();
        samples[i] = t1 - t0;
    }
    f64_stats_t st = f64_compute_stats(samples, trials);
    double mbps = (double)(D5_BG2_KB * z) / st.p50_us; /* bits/us = Mbps */

    printf("%-10s 1-CB  Z=%3d K_pack=1 Imax=%2d es=%d it=%2d  work=%6zuB  p50=%7.2f us/CB  p95=%7.2f  p99=%7.2f  info=%6.1f Mbps\n",
           mode_name, z, max_iters, early_stop, it_used, d5_bg2_work_bytes(plan.z_tot),
           st.p50_us, st.p95_us, st.p99_us, mbps);
    if (csv) {
        fprintf(csv, "%s,1cb,%d,1,%d,%d,%d,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f\n",
                mode_name, z, max_iters, early_stop, it_used, d5_bg2_work_bytes(plan.z_tot),
                st.min_us, st.p50_us, st.mean_us, st.p95_us, st.p99_us, mbps);
    }

    free(samples); free(msg); free(code); free(llr); free(gold_pk); free(out_pk);
}

static void bench_one_kpack(const char *mode_name, const d5_bg2_ops_t *ops, uint8_t *work_mem,
                            int z_base, int k_pack, int max_iters, int early_stop,
                            int warmup, int trials, FILE *csv) {
    d5_bg2_plan_t plan;
    if (d5_bg2_plan_init(&plan, z_base, k_pack) != 0) { fprintf(stderr, "plan_init kpack fail\n"); exit(2); }
    d5_bg2_work_t w;
    d5_bg2_bind_work_mem(&w, plan.z_tot, work_mem);

    int msg_bits = D5_BG2_KB * z_base;
    int msg_bytes = msg_bits >> 3;
    uint8_t *msg[4], *code[4], *gold_pk[4], *out_pk[4];
    int8_t  *llr[4];
    const int8_t *llr_ptrs[4];
    uint8_t *out_ptrs[4];

    for (int c = 0; c < k_pack; c++) {
        msg[c]     = malloc((size_t)msg_bits);
        code[c]    = malloc((size_t)(D5_BG2_COLS * z_base));
        llr[c]     = aligned_alloc(128, (((size_t)(D5_BG2_COLS * z_base)) + 127u) & ~127u);
        gold_pk[c] = malloc((size_t)msg_bytes);
        out_pk[c]  = aligned_alloc(128, (((size_t)msg_bytes) + 127u) & ~127u);
        gen_bg2_bench_cb(z_base, 0x20261203CC00ULL ^ ((uint64_t)z_base << 8) ^ (uint64_t)c,
                         msg[c], code[c], llr[c]);
        pack_bits_msb(msg[c], msg_bits, gold_pk[c]);
        llr_ptrs[c] = llr[c];
        out_ptrs[c] = out_pk[c];
    }

    d5_bg2_work_poison(&w);
    int it_used = 0;
    if (ops->decode_kpack(&plan, &w, llr_ptrs, max_iters, early_stop, out_ptrs, &it_used) != 0 ||
        ops->syndrome_ok(&plan, &w) != 1 ||
        !d5_bg2_work_sentinels_ok(&w) || !d5_bg2_work_mirrors_ok(&w)) {
        fprintf(stderr, "FATAL: kpack verification failed Z=%d kp=%d I=%d es=%d\n",
                z_base, k_pack, max_iters, early_stop);
        exit(3);
    }
    for (int c = 0; c < k_pack; c++) {
        if (memcmp(out_pk[c], gold_pk[c], (size_t)msg_bytes) != 0) {
            fprintf(stderr, "FATAL: kpack bit mismatch cb=%d\n", c);
            exit(3);
        }
    }

    for (int i = 0; i < warmup; i++)
        ops->decode_kpack(&plan, &w, llr_ptrs, max_iters, early_stop, out_ptrs, &it_used);

    double *samples = malloc((size_t)trials * sizeof(double));
    for (int i = 0; i < trials; i++) {
        double t0 = f64_now_us();
        ops->decode_kpack(&plan, &w, llr_ptrs, max_iters, early_stop, out_ptrs, &it_used);
        double t1 = f64_now_us();
        samples[i] = t1 - t0;
    }
    f64_stats_t st = f64_compute_stats(samples, trials);
    double p50_cb = st.p50_us / (double)k_pack;
    double p95_cb = st.p95_us / (double)k_pack;
    double p99_cb = st.p99_us / (double)k_pack;
    double mbps   = (double)(D5_BG2_KB * z_base * k_pack) / st.p50_us;

    printf("%-10s KPACK Z=%3d K_pack=%d Imax=%2d es=%d it=%2d  work=%6zuB  p50=%7.2f us/CB (batch=%6.2f)  p95=%7.2f  p99=%7.2f  info=%6.1f Mbps\n",
           mode_name, z_base, k_pack, max_iters, early_stop, it_used, d5_bg2_work_bytes(plan.z_tot),
           p50_cb, st.p50_us, p95_cb, p99_cb, mbps);
    if (csv) {
        fprintf(csv, "%s,kpack,%d,%d,%d,%d,%d,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f\n",
                mode_name, z_base, k_pack, max_iters, early_stop, it_used, d5_bg2_work_bytes(plan.z_tot),
                st.min_us / k_pack, p50_cb, st.mean_us / k_pack, p95_cb, p99_cb, mbps);
    }

    free(samples);
    for (int c = 0; c < k_pack; c++) {
        free(msg[c]); free(code[c]); free(llr[c]); free(gold_pk[c]); free(out_pk[c]);
    }
}

int main(int argc, char **argv) {
    const char *mode = "a100-tcm";
    int cpu = -1;
    int warmup = 50;
    int trials = 200;
    const char *csv_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trials") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
    }

    int is_x100 = (!strcmp(mode, "x100-vla"));
    int use_tcm = (!strcmp(mode, "a100-tcm"));
    if (cpu < 0) cpu = is_x100 ? 4 : 8;

    int rc = is_x100 ? k3_pin_x100(cpu) : k3_reg_a100(cpu);
    if (rc != 0) {
        fprintf(stderr, "FATAL: pin/register failed mode=%s cpu=%d rc=%d\n", mode, cpu, rc);
        return 2;
    }
    fprintf(stderr, "BG2 bench: mode=%s cpu=%d vlenb=%zu warmup=%d trials=%d\n",
            mode, sched_getcpu(), k3_rd_vlenb(), warmup, trials);

    d5_bg2_ops_t ops;
    if (is_x100) {
        int (*fill)(d5_bg2_ops_t *) = (int (*)(d5_bg2_ops_t *))load_sym("./libd5_bg2_vla.so", "d5_bg2_vla_fill_ops");
        if (fill(&ops) != 0) return 2;
    } else {
        int (*fill)(d5_bg2_ops_t *) = (int (*)(d5_bg2_ops_t *))load_sym("./libd5_bg2_n1024.so", "d5_bg2_n1024_fill_ops");
        if (fill(&ops) != 0) return 2;
    }

    k3_tcm_t tcm = {-1, -1, NULL};
    uint8_t *work_mem = NULL;
    size_t max_wb = (d5_bg2_work_bytes(384) + 127u) & ~127u;
    if (use_tcm) {
        if (k3_tcm_open(&tcm) != 0) { fprintf(stderr, "FATAL: k3_tcm_open failed\n"); return 2; }
        /* Slice 0 of TCM (384 KiB); BG2 Z=384 needs only ~160 KiB */
        work_mem = tcm.base;
    } else {
        work_mem = aligned_alloc(128, max_wb);
    }

    FILE *csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (csv) fprintf(csv, "mode,kind,Z,K_pack,I_max,early_stop,iters_used,work_bytes,min_us_cb,p50_us_cb,mean_us_cb,p95_us_cb,p99_us_cb,info_mbps\n");
    }

    const int zs[] = {32, 64, 96, 128, 192, 224, 256, 288, 352, 384};
    const int iters_list[] = {5, 8, 20};

    for (size_t iz = 0; iz < sizeof(zs) / sizeof(zs[0]); iz++) {
        int z = zs[iz];
        for (size_t ii = 0; ii < sizeof(iters_list) / sizeof(iters_list[0]); ii++) {
            bench_one_1cb(mode, &ops, work_mem, z, iters_list[ii], 0, warmup, trials, csv);
        }
        /* Also benchmark early-stop with I_max=20 */
        bench_one_1cb(mode, &ops, work_mem, z, 20, 1, warmup, trials, csv);
    }

    if (!is_x100 && ops.decode_kpack) {
        for (size_t ii = 0; ii < sizeof(iters_list) / sizeof(iters_list[0]); ii++) {
            bench_one_kpack(mode, &ops, work_mem, 32, 4, iters_list[ii], 0, warmup, trials, csv);
            bench_one_kpack(mode, &ops, work_mem, 64, 2, iters_list[ii], 0, warmup, trials, csv);
        }
        bench_one_kpack(mode, &ops, work_mem, 32, 4, 20, 1, warmup, trials, csv);
        bench_one_kpack(mode, &ops, work_mem, 64, 2, 20, 1, warmup, trials, csv);
    }

    if (csv) fclose(csv);
    if (use_tcm) k3_tcm_close(&tcm);
    else free(work_mem);
    return 0;
}
