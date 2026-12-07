/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * Self-contained correctness test for A100 VLEN=1024 planar Bailey FFT (N=1024, 2048, 4096;
 * forward & inverse; single-symbol and 14-symbol slot) against FP64 DFT and scalar Q15 FFT.
 * Uses 128-byte aligned heap scratch (no /dev/tcm required).
 */
#define _GNU_SOURCE
#include "../common_oran_vec.h"
#include "d2_fft_abi.h"
#include <dlfcn.h>
#include <math.h>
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

static void eval_vs_fp64(int n, const int16_t *got, const double *ref_r, const double *ref_i,
                         int *max_lsb_out, double *snr_db_out) {
    int max_err = 0;
    double sig = 0.0, err = 0.0;
    for (int k = 0; k < n; k++) {
        double gr = (double)got[2 * k];
        double gi = (double)got[2 * k + 1];
        double dr = gr - ref_r[k];
        double di = gi - ref_i[k];
        int er = (int)llround(fabs(dr));
        int ei = (int)llround(fabs(di));
        if (er > max_err) max_err = er;
        if (ei > max_err) max_err = ei;
        sig += ref_r[k] * ref_r[k] + ref_i[k] * ref_i[k];
        err += dr * dr + di * di;
    }
    *max_lsb_out = max_err;
    *snr_db_out = (err > 0.0) ? (10.0 * log10(sig / err)) : 120.0;
}

int main(void) {
    int (*fill_ops)(d2_bailey_ops_t *) = (int (*)(d2_bailey_ops_t *))load_sym("./libd2_bailey_n1024.so", "d2_bailey_fill_ops");
    d2_bailey_ops_t ops;
    if (fill_ops(&ops) != 0) { fprintf(stderr, "fill_ops failed\n"); return 2; }

    float *scratch = aligned_alloc(128, 65536u);
    d2_bailey_plan_t *bplan = aligned_alloc(64, sizeof(*bplan));
    d2_scalar_plan_t *splan = malloc(sizeof(*splan));
    if (!scratch || !bplan || !splan) return 2;

    const int ns[] = {1024, 2048, 4096};
    const int signs[] = {-1, +1};

    for (size_t in = 0; in < sizeof(ns) / sizeof(ns[0]); in++) {
        int n = ns[in];
        int16_t *in_slot  = aligned_alloc(64, (size_t)(14 * 2 * n) * sizeof(int16_t));
        int16_t *out_one  = aligned_alloc(64, (size_t)(2 * n) * sizeof(int16_t));
        int16_t *out_slot = aligned_alloc(64, (size_t)(14 * 2 * n) * sizeof(int16_t));
        int16_t *ref_slot = aligned_alloc(64, (size_t)(14 * 2 * n) * sizeof(int16_t));
        double  *fp64_r   = malloc((size_t)n * sizeof(double));
        double  *fp64_i   = malloc((size_t)n * sizeof(double));

        f64_gen_iq16(in_slot, (size_t)(14 * n), 0x20261203ULL + (uint64_t)n, 4096);

        for (size_t is = 0; is < sizeof(signs) / sizeof(signs[0]); is++) {
            int sgn = signs[is];
            if (d2_bailey_plan_init(bplan, n, sgn) != 0 ||
                d2_scalar_fft_init(splan, n, sgn) != 0) {
                fprintf(stderr, "FAIL: plan init N=%d sign=%d\n", n, sgn);
                return 1;
            }
            if (ops.run_one(bplan, in_slot, out_one, scratch) != 0 ||
                ops.run_slot14(bplan, in_slot, out_slot, scratch) != 0) {
                fprintf(stderr, "FAIL: bailey run failed N=%d sign=%d\n", n, sgn);
                return 1;
            }
            d2_scalar_fft_slot14(splan, in_slot, ref_slot);
            d2_ref_dft_fp64(n, sgn, in_slot, fp64_r, fp64_i);

            if (memcmp(out_one, out_slot, (size_t)(2 * n) * sizeof(int16_t)) != 0) {
                fprintf(stderr, "FAIL: run_one != run_slot14[0] N=%d sign=%d\n", n, sgn);
                return 1;
            }
            int max_lsb_fp64 = 0;
            double snr_db = 0.0;
            eval_vs_fp64(n, out_one, fp64_r, fp64_i, &max_lsb_fp64, &snr_db);

            int max_diff_sc = 0;
            for (int i = 0; i < 14 * 2 * n; i++) {
                int d = abs((int)out_slot[i] - (int)ref_slot[i]);
                if (d > max_diff_sc) max_diff_sc = d;
            }
            printf("[Bailey FFT] N=%4d sign=%+d: vs_fp64 max_lsb=%d SNR=%.2f dB | 14-sym vs_scalar max_diff=%d LSB\n",
                   n, sgn, max_lsb_fp64, snr_db, max_diff_sc);
            if (max_lsb_fp64 > 2 || snr_db < 60.0 || max_diff_sc > 2) {
                fprintf(stderr, "FAIL: accuracy threshold violated N=%d sign=%d\n", n, sgn);
                return 1;
            }
        }
        free(in_slot); free(out_one); free(out_slot); free(ref_slot);
        free(fp64_r); free(fp64_i);
    }

    free(scratch); free(bplan); free(splan);
    puts("SELFTEST 03_PLANAR_BAILEY_FFT PASS");
    return 0;
}
