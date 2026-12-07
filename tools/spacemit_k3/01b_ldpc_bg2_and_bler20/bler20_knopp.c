/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * F65 Head-to-Head Baseline: Raymond Knopp / OAI 1f4c54df8e (knopp_orig.o)
 *
 * Consumes the EXACT SAME deterministic bler20_common.h multi-segment TB stream
 * (TB CRC-24A + CB CRC-24B + filler + 3GPP BG1/BG2 encode + OAI-exact AWGN/8-bit LLR)
 * as bler20_a100.c, running on X100 cores (cpu 4..7, Knopp's fastest cluster on K3;
 * never touches /dev/tcm).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

#include "common/utils/LOG/log.h"
#include "openair1/PHY/CODING/coding_defs.h"
#include "openair1/PHY/CODING/nrLDPC_extern.h"
#include "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_types.h"
int32_t LDPCdecoder(t_nrLDPC_dec_params *, int8_t *, uint8_t *, t_nrLDPC_time_stats *, decode_abort_t *);

#include "common_oran_vec.h"
#include "bler20_common.h"

static const int g_x100_cpus[4] = {4, 5, 6, 7};

static int pin_x100_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0) return -1;
    if (sched_getcpu() != cpu) return -2;
    return 0;
}

typedef struct {
    int n_tbs;
    int n_cbs;
    int tb_errs;
    int cb_errs;
    int fp_crc;
    long sum_iters;
    double *lat_us;
    int lat_cnt;
} kseed_res_t;

typedef struct {
    const bler20_case_t *cs;
    int case_idx;
    int snr_idx;
    int max_iters;
    int n_seeds;
    int tbs_per_seed;
    kseed_res_t *out_seeds;
    int next_seed;
    pthread_mutex_t mu;
} kjob_t;

typedef struct {
    int tid;
    kjob_t *job;
} kwarg_t;

static void run_knopp_seed(const kjob_t *job, int seed_idx, kseed_res_t *res) {
    const bler20_case_t *cs = job->cs;
    memset(res, 0, sizeof(*res));
    res->n_tbs = job->tbs_per_seed;
    res->n_cbs = job->tbs_per_seed * cs->C;
    res->lat_us = malloc((size_t)res->n_cbs * sizeof(double));
    res->lat_cnt = 0;

    bler20_tb_t *tb = malloc(sizeof(bler20_tb_t));
    int8_t  llr_in[68 * 384] __attribute__((aligned(128)));
    uint8_t out_buf[8448]    __attribute__((aligned(128)));
    uint8_t dec_cb[8][1056];

    t_nrLDPC_dec_params p;
    memset(&p, 0, sizeof(p));
    p.BG = (uint8_t)cs->bg;
    p.Z  = (uint16_t)cs->z;
    p.R  = (uint8_t)cs->oai_r_code;
    p.numMaxIter = (uint8_t)job->max_iters;
    p.outMode = nrLDPC_outMode_BIT;
    p.Kprime = (uint32_t)cs->kprime;
    p.n_segments = 1;

    t_nrLDPC_time_stats prof;
    memset(&prof, 0, sizeof(prof));
    decode_abort_t ab;
    init_abort(&ab);

    for (int t = 0; t < job->tbs_per_seed; t++) {
        bler20_gen_tb(cs, job->case_idx, job->snr_idx, seed_idx, t, tb);
        for (int c = 0; c < cs->C; c++) {
            memset(llr_in, 0, sizeof(llr_in));
            memcpy(llr_in, tb->cb_llr[c], (size_t)(bler20_cols(cs) * cs->z));
            set_abort(&ab, false);
            double t0 = f64_now_us();
            int32_t it_u = LDPCdecoder(&p, llr_in, out_buf, &prof, &ab);
            double t1 = f64_now_us();
            if (it_u < 1) it_u = job->max_iters;
            if (it_u > job->max_iters) it_u = job->max_iters;
            res->lat_us[res->lat_cnt++] = t1 - t0;
            res->sum_iters += it_u;
            memcpy(dec_cb[c], out_buf, (size_t)tb->cb_bytes);
        }
        bler20_tb_check_t chk = bler20_check_tb(tb, dec_cb);
        res->cb_errs += chk.cb_errs;
        res->tb_errs += chk.tb_err;
        res->fp_crc  += chk.false_pos_crc;
    }
    free(tb);
}

static void *kworker_fn(void *arg) {
    kwarg_t *wa = (kwarg_t *)arg;
    int cpu = g_x100_cpus[wa->tid];
    if (pin_x100_cpu(cpu) != 0) {
        fprintf(stderr, "FATAL: knopp worker %d pin_x100(%d) failed\n", wa->tid, cpu);
        exit(2);
    }
    kjob_t *job = wa->job;
    for (;;) {
        pthread_mutex_lock(&job->mu);
        int s = job->next_seed++;
        pthread_mutex_unlock(&job->mu);
        if (s >= job->n_seeds) break;
        run_knopp_seed(job, s, &job->out_seeds[s]);
    }
    return NULL;
}

static void run_knopp_point(const bler20_case_t *cs, int case_idx, int snr_idx,
                            int max_iters, int n_seeds, int tbs_per_seed,
                            int n_threads, FILE *csv_sum, FILE *csv_seed) {
    kseed_res_t seeds[16];
    kjob_t job;
    memset(&job, 0, sizeof(job));
    job.cs = cs;
    job.case_idx = case_idx;
    job.snr_idx = snr_idx;
    job.max_iters = max_iters;
    job.n_seeds = n_seeds;
    job.tbs_per_seed = tbs_per_seed;
    job.out_seeds = seeds;
    pthread_mutex_init(&job.mu, NULL);

    pthread_t th[4];
    kwarg_t wa[4];
    for (int i = 0; i < n_threads; i++) {
        wa[i].tid = i;
        wa[i].job = &job;
        pthread_create(&th[i], NULL, kworker_fn, &wa[i]);
    }
    for (int i = 0; i < n_threads; i++) pthread_join(th[i], NULL);
    pthread_mutex_destroy(&job.mu);

    int tot_tbs = 0, tot_cbs = 0, tot_tb_err = 0, tot_cb_err = 0, tot_fp_crc = 0;
    long tot_it = 0;
    int tot_lat = 0;
    double min_tb = 1.0, max_tb = 0.0, sum_sq = 0.0;

    for (int s = 0; s < n_seeds; s++) {
        tot_tbs    += seeds[s].n_tbs;
        tot_cbs    += seeds[s].n_cbs;
        tot_tb_err += seeds[s].tb_errs;
        tot_cb_err += seeds[s].cb_errs;
        tot_fp_crc += seeds[s].fp_crc;
        tot_it     += seeds[s].sum_iters;
        tot_lat    += seeds[s].lat_cnt;
        double sb = (double)seeds[s].tb_errs / (double)seeds[s].n_tbs;
        if (sb < min_tb) min_tb = sb;
        if (sb > max_tb) max_tb = sb;
        if (csv_seed) {
            fprintf(csv_seed, "%s,knopp_orig_x100,%d,%d,1,%d,%d/%d,%d,1,%.2f,%d,%d,%d,%d,%.6f,%.6f,%.3f\n",
                    cs->name, cs->bg, cs->z, cs->C, cs->r_num, cs->r_den,
                    max_iters, cs->ebno_db[snr_idx], s,
                    seeds[s].n_tbs, seeds[s].tb_errs, seeds[s].cb_errs,
                    sb, (double)seeds[s].cb_errs / (double)seeds[s].n_cbs,
                    (double)seeds[s].sum_iters / (double)seeds[s].n_cbs);
        }
    }
    double tb_bler = (double)tot_tb_err / (double)tot_tbs;
    double cb_bler = (double)tot_cb_err / (double)tot_cbs;
    double pred_tb = 1.0 - pow(1.0 - cb_bler, (double)cs->C);
    for (int s = 0; s < n_seeds; s++) {
        double d = ((double)seeds[s].tb_errs / (double)seeds[s].n_tbs) - tb_bler;
        sum_sq += d * d;
    }
    double std_tb = (n_seeds > 1) ? sqrt(sum_sq / (double)(n_seeds - 1)) : 0.0;

    double *all_lat = malloc((size_t)tot_lat * sizeof(double));
    int pos = 0;
    for (int s = 0; s < n_seeds; s++) {
        memcpy(all_lat + pos, seeds[s].lat_us, (size_t)seeds[s].lat_cnt * sizeof(double));
        pos += seeds[s].lat_cnt;
        free(seeds[s].lat_us);
    }
    f64_stats_t st = f64_compute_stats(all_lat, tot_lat);
    free(all_lat);
    double avg_it = (double)tot_it / (double)tot_cbs;

    printf("  [KNOPP] %-16s EbN0=%4.2fdB I=%2d | TB_BLER=%.4f (%4d/%4d, seed=[%.3f..%.3f] sd=%.4f) | CB_BLER=%.4f | it=%5.2f | p50=%6.1f p99=%6.1f us/CB | fpC=%d\n",
           cs->name, cs->ebno_db[snr_idx], max_iters,
           tb_bler, tot_tb_err, tot_tbs, min_tb, max_tb, std_tb,
           cb_bler, avg_it, st.p50_us, st.p99_us, tot_fp_crc);
    fflush(stdout);

    if (csv_sum) {
        fprintf(csv_sum, "%s,knopp_orig_x100,%d,%d,1,%d,%d/%d,%d,1,%.2f,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f,0,%d,0,0,0\n",
                cs->name, cs->bg, cs->z, cs->C, cs->r_num, cs->r_den,
                max_iters, cs->ebno_db[snr_idx],
                tot_tbs, tot_cbs, tot_tb_err, tot_cb_err,
                tb_bler, min_tb, max_tb, std_tb, cb_bler, pred_tb,
                avg_it, st.p50_us, st.p99_us, tot_fp_crc);
        fflush(csv_sum);
    }
}

int main(int argc, char **argv) {
    setenv("SPACEMIT_NO_HMP", "1", 1);
    logInit();

    int n_seeds = 5;
    int tbs_per_seed = 200;
    int n_threads = 4;
    const char *sum_path  = "results/bler20_knopp_summary.csv";
    const char *seed_path = "results/bler20_knopp_per_seed.csv";
    const char *only_case = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seeds") && i + 1 < argc) n_seeds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tbs") && i + 1 < argc) tbs_per_seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--case") && i + 1 < argc) only_case = argv[++i];
        else if (!strcmp(argv[i], "--sum-csv") && i + 1 < argc) sum_path = argv[++i];
        else if (!strcmp(argv[i], "--seed-csv") && i + 1 < argc) seed_path = argv[++i];
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 4) n_threads = 4;

    FILE *csv_sum = fopen(sum_path, "w");
    FILE *csv_seed = fopen(seed_path, "w");
    if (csv_sum)
        fprintf(csv_sum, "case,impl,bg,Z,k_pack,C,rate,I_max,early_stop,ebno_db,tot_tbs,tot_cbs,tb_errs,cb_errs,tb_bler,seed_min_bler,seed_max_bler,seed_std_bler,cb_bler,pred_tb_bler,avg_iters,p50_us_cb,p99_us_cb,fp_syn,fp_crc,scalar_mismatch,sent_err,mir_err\n");
    if (csv_seed)
        fprintf(csv_seed, "case,impl,bg,Z,k_pack,C,rate,I_max,early_stop,ebno_db,seed_idx,n_tbs,tb_errs,cb_errs,tb_bler,cb_bler,avg_iters\n");

    const int caps[4] = {5, 8, 10, 20};
    double t_start = f64_now_us();
    for (int ci = 0; ci < BLER20_NUM_CASES; ci++) {
        const bler20_case_t *cs = &BLER20_CASES[ci];
        if (!cs->run_knopp) continue;
        if (only_case && strcmp(only_case, cs->name) != 0) continue;
        printf("\n=== KNOPP CASE: %s (BG%d Z=%d C=%d K'=%d R=%d/%d [oaiR=%d], %d seeds x %d TBs) ===\n",
               cs->name, cs->bg, cs->z, cs->C, cs->kprime, cs->r_num, cs->r_den, cs->oai_r_code,
               n_seeds, tbs_per_seed);
        for (int si = 0; si < cs->n_snr; si++) {
            for (int ic = 0; ic < 4; ic++) {
                run_knopp_point(cs, ci, si, caps[ic], n_seeds, tbs_per_seed, n_threads, csv_sum, csv_seed);
            }
        }
    }
    double t_end = f64_now_us();
    printf("\nBLER20_KNOPP DONE in %.1f s\n", (t_end - t_start) * 1e-6);

    if (csv_sum) fclose(csv_sum);
    if (csv_seed) fclose(csv_seed);
    return 0;
}
