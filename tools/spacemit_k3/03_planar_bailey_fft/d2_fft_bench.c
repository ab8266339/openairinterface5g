/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__riscv_v)
#error "d2_fft_bench.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include <dlfcn.h>
#include <math.h>
#include "k3_rt.h"
#include "d2_fft_abi.h"

#define WARMUP 50
#define TRIALS 200

typedef struct {
    int max_lsb_err;
    double max_abs_err;
    double snr_db;
} acc_metrics_t;

static acc_metrics_t check_accuracy(int n, const int16_t *out_iq, const double *ref_re, const double *ref_im) {
    int max_lsb = 0;
    double max_abs = 0.0;
    double sig_pow = 0.0, err_pow = 0.0;
    for (int k = 0; k < n; k++) {
        double rr = ref_re[k], ri = ref_im[k];
        double or_ = (double)out_iq[2 * k];
        double oi_ = (double)out_iq[2 * k + 1];
        int lsb_r = abs((int)out_iq[2 * k]     - (int)llround(rr));
        int lsb_i = abs((int)out_iq[2 * k + 1] - (int)llround(ri));
        if (lsb_r > max_lsb) max_lsb = lsb_r;
        if (lsb_i > max_lsb) max_lsb = lsb_i;
        double er = fabs(or_ - rr), ei = fabs(oi_ - ri);
        if (er > max_abs) max_abs = er;
        if (ei > max_abs) max_abs = ei;
        sig_pow += rr * rr + ri * ri;
        err_pow += (or_ - rr) * (or_ - rr) + (oi_ - ri) * (oi_ - ri);
    }
    acc_metrics_t m;
    m.max_lsb_err = max_lsb;
    m.max_abs_err = max_abs;
    m.snr_db = (err_pow > 0.0) ? (10.0 * log10(sig_pow / err_pow)) : 999.0;
    return m;
}

static void emit_fft_record(FILE *fp, const char *impl, int n,
                            const f64_stats_t *s1, const f64_stats_t *s14,
                            const acc_metrics_t *acc, double cyc1, double cyc14, int comma) {
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"impl\": \"%s\",\n      \"n_fft\": %d,\n", impl, n);
    fprintf(fp, "      \"single_symbol_1xN\": "); k3_print_stats_json(fp, s1); fprintf(fp, ",\n");
    fprintf(fp, "      \"slot_14xN\": "); k3_print_stats_json(fp, s14); fprintf(fp, ",\n");
    fprintf(fp, "      \"slot_per_symbol_p50_us\": %.4f,\n", s14->p50_us / 14.0);
    fprintf(fp, "      \"cycles_1xN\": %.1f,\n      \"cycles_14xN\": %.1f,\n", cyc1, cyc14);
    fprintf(fp, "      \"max_lsb_err\": %d,\n      \"max_abs_err_vs_fp64\": %.5f,\n      \"snr_db\": %.2f\n",
            acc->max_lsb_err, acc->max_abs_err, acc->snr_db);
    fprintf(fp, "    }%s\n", comma ? "," : "");
}

int main(int argc, char **argv) {
    const char *mode = NULL;
    const char *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
    }
    if (!mode || !out_path) {
        fprintf(stderr, "Usage: %s --mode <x100|a100> --out <json>\n", argv[0]);
        return 1;
    }

    int is_a100 = (strcmp(mode, "a100") == 0);
    int cpu = is_a100 ? 8 : 4;
    int rc = is_a100 ? k3_reg_a100(cpu) : k3_pin_x100(cpu);
    if (rc != 0) {
        fprintf(stderr, "Cluster bind failed mode=%s rc=%d\n", mode, rc);
        return 2;
    }

    void *dl_fftw = dlopen("./libd2_fftw_vla.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_fftw) { fprintf(stderr, "dlopen fftw failed: %s\n", dlerror()); return 3; }
    int (*fill_fftw)(d2_fftw_ops_t *) = (int (*)(d2_fftw_ops_t *))dlsym(dl_fftw, "d2_fftw_fill_ops");
    d2_fftw_ops_t fftw_ops;
    if (!fill_fftw || fill_fftw(&fftw_ops) != 0) return 4;

    void *dl_bailey = NULL;
    d2_bailey_ops_t bailey_ops;
    k3_tcm_t tcm = {-1, -1, NULL};
    if (is_a100) {
        dl_bailey = dlopen("./libd2_bailey_n1024.so", RTLD_NOW | RTLD_LOCAL);
        if (!dl_bailey) { fprintf(stderr, "dlopen bailey failed: %s\n", dlerror()); return 5; }
        int (*fill_b)(d2_bailey_ops_t *) = (int (*)(d2_bailey_ops_t *))dlsym(dl_bailey, "d2_bailey_fill_ops");
        if (!fill_b || fill_b(&bailey_ops) != 0) return 6;
        if (k3_tcm_open(&tcm) != 0) { fprintf(stderr, "k3_tcm_open failed!\n"); return 7; }
    }

    k3_pmu_t pmu;
    k3_pmu_open(&pmu);

    FILE *fp = fopen(out_path, "w");
    if (!fp) return 8;
    fprintf(fp, "{\n  \"mode\": \"%s\",\n  \"cpu\": %d,\n  \"vlen_bits\": %zu,\n  \"results\": [\n",
            mode, cpu, k3_rd_vlenb() * 8u);

    const int ns[3] = {1024, 2048, 4096};
    double s1_arr[TRIALS], s14_arr[TRIALS];

    for (int ni = 0; ni < 3; ni++) {
        int n = ns[ni];
        int is_last_n = (ni == 2);
        int16_t *in_slot  = aligned_alloc(64, (size_t)(14 * 2 * n) * sizeof(int16_t));
        int16_t *out_slot = aligned_alloc(64, (size_t)(14 * 2 * n) * sizeof(int16_t));
        double *ref_re = malloc((size_t)n * sizeof(double));
        double *ref_im = malloc((size_t)n * sizeof(double));

        /* Generate deterministic Q15 IQ with F64_SEED_BASE (amp=4096 avoids output saturation) */
        f64_gen_iq16(in_slot, (size_t)(14 * n), F64_SEED_BASE + (uint64_t)n, 4096);
        d2_ref_dft_fp64(n, -1, in_slot, ref_re, ref_im);

        /* 1. Scalar */
        d2_scalar_plan_t *sp = calloc(1, sizeof(d2_scalar_plan_t));
        d2_scalar_fft_init(sp, n, -1);
        d2_scalar_fft_run(sp, in_slot, out_slot);
        acc_metrics_t acc_sc = check_accuracy(n, out_slot, ref_re, ref_im);
        if (acc_sc.max_lsb_err > 3 || acc_sc.snr_db < 65.0) {
            fprintf(stderr, "Scalar FFT verify fail n=%d lsb=%d snr=%.2f\n", n, acc_sc.max_lsb_err, acc_sc.snr_db);
            return 10;
        }
        for (int w = 0; w < WARMUP; w++) d2_scalar_fft_run(sp, in_slot, out_slot);
        uint64_t c0, ins0;
        k3_pmu_start(&pmu);
        for (int t = 0; t < TRIALS; t++) {
            double t0 = f64_now_us();
            d2_scalar_fft_run(sp, in_slot, out_slot);
            s1_arr[t] = f64_now_us() - t0;
        }
        k3_pmu_stop(&pmu, &c0, &ins0);
        f64_stats_t st_sc1 = f64_compute_stats(s1_arr, TRIALS);

        for (int w = 0; w < 20; w++) d2_scalar_fft_slot14(sp, in_slot, out_slot);
        uint64_t c14, ins14;
        int sc14_trials = 60; /* scalar 14x4096 is ~4ms/slot -> 60 trials = 240ms */
        k3_pmu_start(&pmu);
        for (int t = 0; t < sc14_trials; t++) {
            double t0 = f64_now_us();
            d2_scalar_fft_slot14(sp, in_slot, out_slot);
            s14_arr[t] = f64_now_us() - t0;
        }
        k3_pmu_stop(&pmu, &c14, &ins14);
        f64_stats_t st_sc14 = f64_compute_stats(s14_arr, sc14_trials);
        emit_fft_record(fp, is_a100 ? "Scalar_A100" : "Scalar_X100", n,
                        &st_sc1, &st_sc14, &acc_sc, (double)c0 / TRIALS, (double)c14 / sc14_trials, 1);
        free(sp);

        /* 2. FFTW3f + RVV Q15<->FP32 */
        void *fw = fftw_ops.create(n, -1);
        /* Re-fill in_slot after FFTW_MEASURE (FFTW_MEASURE overwrites planning buffers, not in_slot, but keep clean) */
        memset(out_slot, 0, (size_t)(14 * 2 * n) * sizeof(int16_t));
        fftw_ops.run_one(fw, in_slot, out_slot);
        acc_metrics_t acc_fw = check_accuracy(n, out_slot, ref_re, ref_im);
        if (acc_fw.max_lsb_err > 3 || acc_fw.snr_db < 65.0) {
            fprintf(stderr, "FFTW verify fail n=%d lsb=%d snr=%.2f\n", n, acc_fw.max_lsb_err, acc_fw.snr_db);
            return 11;
        }
        for (int w = 0; w < WARMUP; w++) fftw_ops.run_one(fw, in_slot, out_slot);
        k3_pmu_start(&pmu);
        for (int t = 0; t < TRIALS; t++) {
            double t0 = f64_now_us();
            fftw_ops.run_one(fw, in_slot, out_slot);
            s1_arr[t] = f64_now_us() - t0;
        }
        k3_pmu_stop(&pmu, &c0, &ins0);
        f64_stats_t st_fw1 = f64_compute_stats(s1_arr, TRIALS);

        for (int w = 0; w < WARMUP; w++) fftw_ops.run_slot14(fw, in_slot, out_slot);
        k3_pmu_start(&pmu);
        for (int t = 0; t < TRIALS; t++) {
            double t0 = f64_now_us();
            fftw_ops.run_slot14(fw, in_slot, out_slot);
            s14_arr[t] = f64_now_us() - t0;
        }
        k3_pmu_stop(&pmu, &c14, &ins14);
        f64_stats_t st_fw14 = f64_compute_stats(s14_arr, TRIALS);
        emit_fft_record(fp, is_a100 ? "A100_VLA_FFTW3f" : "X100_RVV256_FFTW3f", n,
                        &st_fw1, &st_fw14, &acc_fw, (double)c0 / TRIALS, (double)c14 / TRIALS,
                        (is_a100 || !is_last_n) ? 1 : 0);
        fftw_ops.destroy(fw);

        /* 3. A100 Native VLEN=1024 Zero-Spill Bailey (L1 stack & TCM scratch+plan) */
        if (is_a100) {
            d2_bailey_plan_t *bp = aligned_alloc(64, sizeof(d2_bailey_plan_t));
            d2_bailey_plan_init(bp, n, -1);
            memset(out_slot, 0, (size_t)(14 * 2 * n) * sizeof(int16_t));
            if (bailey_ops.run_one(bp, in_slot, out_slot, NULL) != 0) {
                fprintf(stderr, "Bailey run_one returned error n=%d\n", n);
                return 12;
            }
            acc_metrics_t acc_bl = check_accuracy(n, out_slot, ref_re, ref_im);
            if (acc_bl.max_lsb_err > 3 || acc_bl.snr_db < 65.0) {
                fprintf(stderr, "Bailey verify FAIL n=%d lsb=%d snr=%.2f\n", n, acc_bl.max_lsb_err, acc_bl.snr_db);
                return 13;
            }
            for (int w = 0; w < WARMUP; w++) bailey_ops.run_one(bp, in_slot, out_slot, NULL);
            k3_pmu_start(&pmu);
            for (int t = 0; t < TRIALS; t++) {
                double t0 = f64_now_us();
                bailey_ops.run_one(bp, in_slot, out_slot, NULL);
                s1_arr[t] = f64_now_us() - t0;
            }
            k3_pmu_stop(&pmu, &c0, &ins0);
            f64_stats_t st_b1 = f64_compute_stats(s1_arr, TRIALS);

            for (int w = 0; w < WARMUP; w++) bailey_ops.run_slot14(bp, in_slot, out_slot, NULL);
            k3_pmu_start(&pmu);
            for (int t = 0; t < TRIALS; t++) {
                double t0 = f64_now_us();
                bailey_ops.run_slot14(bp, in_slot, out_slot, NULL);
                s14_arr[t] = f64_now_us() - t0;
            }
            k3_pmu_stop(&pmu, &c14, &ins14);
            f64_stats_t st_b14 = f64_compute_stats(s14_arr, TRIALS);
            emit_fft_record(fp, "A100_Native1024_Bailey_L1", n,
                            &st_b1, &st_b14, &acc_bl, (double)c0 / TRIALS, (double)c14 / TRIALS, 1);

            /* Also run with plan + scratch in /dev/tcm (frees all 32 KiB L1D for IQ streams!) */
            float *tcm_scratch = (float *)(tcm.base + 0); /* first 64 KiB = scratch */
            d2_bailey_plan_t *bp_tcm = (d2_bailey_plan_t *)(tcm.base + 65536); /* next 64 KiB = plan */
            memcpy(bp_tcm, bp, sizeof(d2_bailey_plan_t));
            memset(out_slot, 0, (size_t)(14 * 2 * n) * sizeof(int16_t));
            bailey_ops.run_one(bp_tcm, in_slot, out_slot, tcm_scratch);
            acc_metrics_t acc_bt = check_accuracy(n, out_slot, ref_re, ref_im);

            for (int w = 0; w < WARMUP; w++) bailey_ops.run_one(bp_tcm, in_slot, out_slot, tcm_scratch);
            k3_pmu_start(&pmu);
            for (int t = 0; t < TRIALS; t++) {
                double t0 = f64_now_us();
                bailey_ops.run_one(bp_tcm, in_slot, out_slot, tcm_scratch);
                s1_arr[t] = f64_now_us() - t0;
            }
            k3_pmu_stop(&pmu, &c0, &ins0);
            f64_stats_t st_bt1 = f64_compute_stats(s1_arr, TRIALS);

            for (int w = 0; w < WARMUP; w++) bailey_ops.run_slot14(bp_tcm, in_slot, out_slot, tcm_scratch);
            k3_pmu_start(&pmu);
            for (int t = 0; t < TRIALS; t++) {
                double t0 = f64_now_us();
                bailey_ops.run_slot14(bp_tcm, in_slot, out_slot, tcm_scratch);
                s14_arr[t] = f64_now_us() - t0;
            }
            k3_pmu_stop(&pmu, &c14, &ins14);
            f64_stats_t st_bt14 = f64_compute_stats(s14_arr, TRIALS);
            emit_fft_record(fp, "A100_Native1024_Bailey_TCM", n,
                            &st_bt1, &st_bt14, &acc_bt, (double)c0 / TRIALS, (double)c14 / TRIALS,
                            !is_last_n ? 1 : 0);
            free(bp);
        }

        free(in_slot); free(out_slot); free(ref_re); free(ref_im);
    }

    fprintf(fp, "  ]\n}\n");
    fclose(fp);
    if (is_a100) {
        k3_tcm_close(&tcm);
        dlclose(dl_bailey);
    }
    k3_pmu_close(&pmu);
    dlclose(dl_fftw);
    return 0;
}
