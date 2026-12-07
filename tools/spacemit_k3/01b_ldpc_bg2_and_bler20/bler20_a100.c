/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * F65 Live SpacemiT K3 A100 TCM 20-Iteration Multi-Segment TB Multi-Seed BLER Suite
 *
 * Tests BOTH BG1 (shipped libf63_ldpc_v1024_fast.so + libd5_ldpc_n1024.so K_pack=4)
 * and BG2 (new 0-spill libd5_bg2_n1024.so 1-CB + K_pack=4) on live A100 cores with /dev/tcm.
 *
 * Features:
 *  - 5 independent seeds x 200 TBs/seed = 1,000 TBs per SNR point (multi-segment C in {1, 4, 8})
 *  - Parallel execution across 4 isolated A100 cores (cpu 8,10,12,14), each with its own
 *    dedicated 384 KiB TCM slice (zero cross-core / TCM lock contention!)
 *  - Explicit I_max in {5, 8, 10, 20} (early_stop=1) PLUS fixed I=20 (early_stop=0) oscillation check
 *  - Bit-exactness audit vs exact scalar layered reference at I_max=20 on every SNR point
 *  - Sentinel, mirror, false-positive syndrome, and false-positive CRC-24A/24B audit counters
 */
#define _GNU_SOURCE
#include "k3_rt.h"
#include "bler20_common.h"
#include "d5_ldpc_abi.h"
#include "d5_bg2_abi.h"
#include "f63_ldpc_v1024_fast.h"
#include "t6z_layout.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Dynamically loaded A100 kernels */
static int (*g_f63_prep)(const f63_ldpc_fast_plan *, t5q_work *, const int8_t *);
static int (*g_f63_kern)(const f63_ldpc_fast_plan *, t5q_work *, int, int, int *);
static int (*g_f63_synd)(const f63_ldpc_fast_plan *, const t5q_work *);
static int (*g_f63_exp)(const f63_ldpc_fast_plan *, const t5q_work *, uint8_t *, size_t, int, int);

static d5_ldpc_ops_t g_bg1_d5_ops;
static d5_bg2_ops_t  g_bg2_ops;

static t5q_graphs         g_bg1_graphs;
static f63_ldpc_fast_plan g_bg1_f63_plan;
static d5_ldpc_plan_t     g_bg1_kp4_plan;
static d5_ldpc_plan_t     g_bg1_z32_1cb_plan;
static d5_bg2_plan_t      g_bg2_z384_plan;
static d5_bg2_plan_t      g_bg2_kp4_plan;
static d5_bg2_plan_t      g_bg2_z32_1cb_plan;

static uint8_t *g_tcm_base = NULL;
static const int g_a100_cpus[8] = {8, 10, 12, 14, 9, 11, 13, 15};

static void *load_sym_so(void *h, const char *sym) {
    void *p = dlsym(h, sym);
    if (!p) { fprintf(stderr, "dlsym(%s) failed: %s\n", sym, dlerror()); exit(2); }
    return p;
}

static inline int16_t sat_i16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

/* Exact scalar layered reference over the EXACT f63_ldpc_fast_plan (same row order & arithmetic) */
static int scalar_f63_decode(const f63_ldpc_fast_plan *fp, t5q_work *w, const int8_t *llr_68z,
                             int max_iters, int early_stop, uint8_t *out_bytes, int k_bits, int f_bits,
                             int *iters_used_out) {
    const int z = fp->z;
    int16_t *L = w->L;
    int8_t  *R = w->R;
    for (int e = 0; e < T5Q_EDGES; e++)
        memset(R + (size_t)e * (size_t)fp->rstride, 0, (size_t)z);
    for (int c = 0; c < T5Q_COL; c++) {
        int16_t *dst = L + (size_t)c * (size_t)fp->lstride;
        const int8_t *src = llr_68z + (size_t)c * (size_t)z;
        for (int k = 0; k < z; k++) {
            int16_t v = (int16_t)src[k];
            dst[k] = v;
            dst[z + k] = v;
        }
    }
    int8_t q_row[T5Q_MAX_DEG][384];
    int used = max_iters;
    for (int it = 0; it < max_iters; it++) {
        for (int r = 0; r < T5Q_ROW; r++) {
            const f63_fast_row *row = &fp->row[r];
            int deg = (int)row->deg;
            for (int k = 0; k < z; k++) {
                int min1 = 127, min2 = 127, sgn = 0;
                for (int j = 0; j < deg; j++) {
                    const f63_fast_edge *fe = &row->e[j];
                    int sd = (int)L[fe->l_off_s + k] - (int)R[fe->r_off + k];
                    if (sd > 127) sd = 127;
                    if (sd < -127) sd = -127;
                    int8_t qv = (int8_t)sd;
                    q_row[j][k] = qv;
                    int a = (qv < 0) ? -qv : qv;
                    sgn ^= (qv < 0) ? 1 : 0;
                    if (a < min1) { min2 = min1; min1 = a; }
                    else if (a < min2) { min2 = a; }
                }
                for (int j = 0; j < deg; j++) {
                    const f63_fast_edge *fe = &row->e[j];
                    int8_t qv = q_row[j][k];
                    int a = (qv < 0) ? -qv : qv;
                    int mex = (a == min1) ? min2 : min1;
                    int mag = (mex * 3) >> 2;
                    int esgn = sgn ^ ((qv < 0) ? 1 : 0);
                    int8_t rnew = (int8_t)(esgn ? -mag : mag);
                    int8_t rold = R[fe->r_off + k];
                    R[fe->r_off + k] = rnew;
                    int16_t lnew = sat_i16((int32_t)L[fe->l_off_s + k] + (int32_t)rnew - (int32_t)rold);
                    int base = (int)fe->col * fp->lstride;
                    int pos = (int)fe->shift + k;
                    if (pos >= z) pos -= z;
                    L[base + pos] = lnew;
                    L[base + z + pos] = lnew;
                }
            }
        }
        if (early_stop) {
            int ok = 1;
            for (int r = 0; r < T5Q_ROW && ok; r++) {
                const f63_fast_row *row = &fp->row[r];
                int deg = (int)row->deg;
                for (int k = 0; k < z; k++) {
                    uint8_t acc = 0;
                    for (int j = 0; j < deg; j++)
                        acc ^= (L[row->e[j].l_off_s + k] < 0) ? 1u : 0u;
                    if (acc) { ok = 0; break; }
                }
            }
            if (ok) { used = it + 1; break; }
        }
    }
    if (iters_used_out) *iters_used_out = used;
    int info = k_bits - f_bits;
    int nbytes = (k_bits + 7) >> 3;
    memset(out_bytes, 0, (size_t)nbytes);
    for (int i = 0; i < info; i++) {
        int col = i / z, k = i % z;
        if (L[(size_t)col * (size_t)fp->lstride + (size_t)k] < 0)
            out_bytes[i >> 3] |= (uint8_t)(1u << (7 - (i & 7)));
    }
    return 0;
}

static int f63_sentinels_ok(const t5q_work *w) {
    for (int c = 0; c < T5Q_COL; c++)
        for (int s = 0; s < T5Q_SENT_I16; s++)
            if (w->L[(size_t)c * (size_t)w->lstride + (size_t)(2 * w->z + s)] != (int16_t)0x5A5A)
                return 0;
    for (int e = 0; e < T5Q_EDGES; e++)
        for (int s = 0; s < T5Q_SENT_I8; s++)
            if (w->R[(size_t)e * (size_t)w->rstride + (size_t)w->z + (size_t)s] != (int8_t)0x5A)
                return 0;
    return 1;
}

static int f63_mirrors_ok(const t5q_work *w) {
    for (int c = 0; c < T5Q_COL; c++) {
        const int16_t *p = w->L + (size_t)c * (size_t)w->lstride;
        for (int k = 0; k < w->z; k++)
            if (p[k] != p[w->z + k]) return 0;
    }
    return 1;
}

typedef struct {
    int n_tbs;
    int n_cbs;
    int tb_errs;
    int cb_errs;
    int fp_syn;
    int fp_crc;
    int scalar_mismatch;
    int sent_err;
    int mir_err;
    long sum_iters;
    double *lat_us;
    int lat_cnt;
} seed_res_t;

typedef struct {
    const bler20_case_t *cs;
    int case_idx;
    int snr_idx;
    int max_iters;
    int early_stop;
    int n_seeds;
    int tbs_per_seed;
    int audit_scalar_tbs; /* number of seed-0 TBs to cross-check against scalar */
    seed_res_t *out_seeds;
    int next_seed;
    pthread_mutex_t mu;
} sweep_job_t;

typedef struct {
    int tid;
    sweep_job_t *job;
} worker_arg_t;

static void run_one_seed(const sweep_job_t *job, int seed_idx, uint8_t *tcm_slice,
                         seed_res_t *res) {
    const bler20_case_t *cs = job->cs;
    memset(res, 0, sizeof(*res));
    res->n_tbs = job->tbs_per_seed;
    res->n_cbs = job->tbs_per_seed * cs->C;
    int max_lat = (cs->k_pack > 1) ? job->tbs_per_seed : (job->tbs_per_seed * cs->C);
    res->lat_us = malloc((size_t)max_lat * sizeof(double));
    res->lat_cnt = 0;

    /* Setup A100 TCM workspace */
    t5q_work w_f63;
    d5_ldpc_work_t w_bg1_kp4;
    d5_bg2_work_t w_bg2;

    if (cs->bg == 1 && cs->k_pack == 1) {
        w_f63.z = 384;
        w_f63.lstride = T6Z_LSTRIDE(384);
        w_f63.rstride = T6Z_RSTRIDE(384);
        w_f63.qstride = T6Z_QSTRIDE(384);
        w_f63.L = (int16_t *)(tcm_slice + T6Z_OFF_L);
        w_f63.R = (int8_t *)(tcm_slice + T6Z_OFF_R(384));
        w_f63.q = (int8_t *)(tcm_slice + T6Z_OFF_Q(384));
        t5q_work_poison(&w_f63);
    } else if (cs->bg == 1 && cs->k_pack == 4) {
        d5_bind_work_mem(&w_bg1_kp4, g_bg1_kp4_plan.z_tot, tcm_slice);
    } else if (cs->bg == 2 && cs->k_pack == 1) {
        d5_bg2_bind_work_mem(&w_bg2, g_bg2_z384_plan.z_tot, tcm_slice);
        d5_bg2_work_poison(&w_bg2);
    } else {
        d5_bg2_bind_work_mem(&w_bg2, g_bg2_kp4_plan.z_tot, tcm_slice);
        d5_bg2_work_poison(&w_bg2);
    }

    /* Scalar audit scratch (DRAM heap, used only for seed 0 first audit_scalar_tbs TBs) */
    uint8_t *sc_mem = NULL;
    t5q_work w_f63_sc = {0};
    d5_ldpc_work_t w_bg1_sc = {0};
    d5_bg2_work_t w_bg2_sc = {0};
    int do_audit = (seed_idx == 0 && job->audit_scalar_tbs > 0);
    if (do_audit) {
        sc_mem = aligned_alloc(128, 393216);
        if (cs->bg == 1 && cs->k_pack == 1) {
            w_f63_sc.z = 384;
            w_f63_sc.lstride = T6Z_LSTRIDE(384);
            w_f63_sc.rstride = T6Z_RSTRIDE(384);
            w_f63_sc.qstride = T6Z_QSTRIDE(384);
            w_f63_sc.L = (int16_t *)(sc_mem + T6Z_OFF_L);
            w_f63_sc.R = (int8_t *)(sc_mem + T6Z_OFF_R(384));
            w_f63_sc.q = (int8_t *)(sc_mem + T6Z_OFF_Q(384));
        } else if (cs->bg == 1 && cs->k_pack == 4) {
            d5_bind_work_mem(&w_bg1_sc, g_bg1_z32_1cb_plan.z_tot, sc_mem);
        } else if (cs->bg == 2 && cs->k_pack == 1) {
            d5_bg2_bind_work_mem(&w_bg2_sc, g_bg2_z384_plan.z_tot, sc_mem);
        } else {
            d5_bg2_bind_work_mem(&w_bg2_sc, g_bg2_z32_1cb_plan.z_tot, sc_mem);
        }
    }

    bler20_tb_t *tb = malloc(sizeof(bler20_tb_t));
    uint8_t dec_cb[8][1056];
    uint8_t sc_out[1056];

    for (int t = 0; t < job->tbs_per_seed; t++) {
        bler20_gen_tb(cs, job->case_idx, job->snr_idx, seed_idx, t, tb);
        int audit_this = (do_audit && t < job->audit_scalar_tbs);

        if (cs->k_pack == 1) {
            for (int c = 0; c < cs->C; c++) {
                int it_u = job->max_iters;
                int syn_ok = 0;
                double t0 = f64_now_us();
                if (cs->bg == 1) {
                    g_f63_prep(&g_bg1_f63_plan, &w_f63, tb->cb_llr[c]);
                    g_f63_kern(&g_bg1_f63_plan, &w_f63, job->max_iters, job->early_stop, &it_u);
                    g_f63_exp(&g_bg1_f63_plan, &w_f63, dec_cb[c], sizeof(dec_cb[c]), tb->K, tb->F);
                } else {
                    g_bg2_ops.decode_1cb(&g_bg2_z384_plan, &w_bg2, tb->cb_llr[c],
                                         job->max_iters, job->early_stop, dec_cb[c], &it_u);
                }
                double t1 = f64_now_us();
                res->lat_us[res->lat_cnt++] = t1 - t0;
                res->sum_iters += it_u;

                /* Check syndrome & false-positive syndrome */
                if (cs->bg == 1)
                    syn_ok = g_f63_synd(&g_bg1_f63_plan, &w_f63);
                else
                    syn_ok = g_bg2_ops.syndrome_ok(&g_bg2_z384_plan, &w_bg2);

                int cb_bad = (memcmp(dec_cb[c], tb->cb_gold[c], (size_t)tb->cb_bytes) != 0);
                if (syn_ok == 1 && cb_bad) res->fp_syn++;

                if (audit_this) {
                    int sc_it = 0;
                    if (cs->bg == 1) {
                        if (!f63_sentinels_ok(&w_f63)) res->sent_err++;
                        if (!f63_mirrors_ok(&w_f63))   res->mir_err++;
                        scalar_f63_decode(&g_bg1_f63_plan, &w_f63_sc, tb->cb_llr[c],
                                          job->max_iters, job->early_stop, sc_out, tb->K, tb->F, &sc_it);
                    } else {
                        if (!d5_bg2_work_sentinels_ok(&w_bg2)) res->sent_err++;
                        if (!d5_bg2_work_mirrors_ok(&w_bg2))   res->mir_err++;
                        d5_bg2_scalar_decode_1cb(&g_bg2_z384_plan, &w_bg2_sc, tb->cb_llr[c],
                                                 job->max_iters, job->early_stop, sc_out, &sc_it);
                    }
                    if (sc_it != it_u || memcmp(sc_out, dec_cb[c], (size_t)tb->cb_bytes) != 0)
                        res->scalar_mismatch++;
                }
            }
        } else {
            /* Sub-tile K_pack=4 (C=4 independent CBs decoded in ONE 128-lane A100 register pass!) */
            const int8_t *llr_ptrs[4] = {tb->cb_llr[0], tb->cb_llr[1], tb->cb_llr[2], tb->cb_llr[3]};
            uint8_t *out_ptrs[4]      = {dec_cb[0], dec_cb[1], dec_cb[2], dec_cb[3]};
            int it_u = job->max_iters;
            double t0 = f64_now_us();
            if (cs->bg == 1) {
                g_bg1_d5_ops.decode_kpack(&g_bg1_kp4_plan, &w_bg1_kp4, llr_ptrs, job->max_iters, out_ptrs);
                it_u = job->max_iters;
            } else {
                g_bg2_ops.decode_kpack(&g_bg2_kp4_plan, &w_bg2, llr_ptrs,
                                       job->max_iters, job->early_stop, out_ptrs, &it_u);
            }
            double t1 = f64_now_us();
            res->lat_us[res->lat_cnt++] = (t1 - t0) / 4.0; /* amortized us/CB */
            res->sum_iters += (long)it_u * 4L;

            if (cs->bg == 2) {
                int syn_all = g_bg2_ops.syndrome_ok(&g_bg2_kp4_plan, &w_bg2);
                if (syn_all == 1) {
                    for (int c = 0; c < 4; c++)
                        if (memcmp(dec_cb[c], tb->cb_gold[c], (size_t)tb->cb_bytes) != 0) res->fp_syn++;
                }
            }
            if (audit_this) {
                if (cs->bg == 2) {
                    if (!d5_bg2_work_sentinels_ok(&w_bg2)) res->sent_err++;
                    if (!d5_bg2_work_mirrors_ok(&w_bg2))   res->mir_err++;
                }
                for (int c = 0; c < 4; c++) {
                    if (cs->bg == 1) {
                        d5_scalar_decode_1cb(&g_bg1_z32_1cb_plan, &w_bg1_sc, tb->cb_llr[c], it_u, sc_out);
                    } else {
                        d5_bg2_scalar_decode_1cb(&g_bg2_z32_1cb_plan, &w_bg2_sc, tb->cb_llr[c], it_u, 0, sc_out, NULL);
                    }
                    if (memcmp(sc_out, dec_cb[c], (size_t)tb->cb_bytes) != 0)
                        res->scalar_mismatch++;
                }
            }
        }

        bler20_tb_check_t chk = bler20_check_tb(tb, dec_cb);
        res->cb_errs += chk.cb_errs;
        res->tb_errs += chk.tb_err;
        res->fp_crc  += chk.false_pos_crc;
    }

    /* Final sentinel & mirror check after entire seed run */
    if (cs->bg == 1 && cs->k_pack == 1) {
        if (!f63_sentinels_ok(&w_f63)) res->sent_err++;
        if (!f63_mirrors_ok(&w_f63))   res->mir_err++;
    } else if (cs->bg == 2) {
        if (!d5_bg2_work_sentinels_ok(&w_bg2)) res->sent_err++;
        if (!d5_bg2_work_mirrors_ok(&w_bg2))   res->mir_err++;
    }

    free(tb);
    if (sc_mem) free(sc_mem);
}

static void *worker_fn(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    int cpu = g_a100_cpus[wa->tid];
    if (k3_reg_a100(cpu) != 0) {
        fprintf(stderr, "FATAL: worker %d k3_reg_a100(%d) failed\n", wa->tid, cpu);
        exit(2);
    }
    /* SpacemiT K3 TCM topology: A100 core (8 + k) MUST use local block k (45 GB/s vs 0.4 GB/s remote!) */
    uint8_t *slice = g_tcm_base + (size_t)(cpu - 8) * K3_TCM_BLOCK;
    sweep_job_t *job = wa->job;
    for (;;) {
        pthread_mutex_lock(&job->mu);
        int s = job->next_seed++;
        pthread_mutex_unlock(&job->mu);
        if (s >= job->n_seeds) break;
        run_one_seed(job, s, slice, &job->out_seeds[s]);
    }
    return NULL;
}

static void run_point(const bler20_case_t *cs, int case_idx, int snr_idx,
                      int max_iters, int early_stop, int n_seeds, int tbs_per_seed,
                      int n_threads, int audit_scalar, FILE *csv_sum, FILE *csv_seed) {
    seed_res_t seeds[16];
    sweep_job_t job;
    memset(&job, 0, sizeof(job));
    job.cs = cs;
    job.case_idx = case_idx;
    job.snr_idx = snr_idx;
    job.max_iters = max_iters;
    job.early_stop = early_stop;
    job.n_seeds = n_seeds;
    job.tbs_per_seed = tbs_per_seed;
    job.audit_scalar_tbs = audit_scalar;
    job.out_seeds = seeds;
    pthread_mutex_init(&job.mu, NULL);

    pthread_t th[8];
    worker_arg_t wa[8];
    for (int i = 0; i < n_threads; i++) {
        wa[i].tid = i;
        wa[i].job = &job;
        pthread_create(&th[i], NULL, worker_fn, &wa[i]);
    }
    for (int i = 0; i < n_threads; i++) pthread_join(th[i], NULL);
    pthread_mutex_destroy(&job.mu);

    int tot_tbs = 0, tot_cbs = 0, tot_tb_err = 0, tot_cb_err = 0;
    int tot_fp_syn = 0, tot_fp_crc = 0, tot_sc_mis = 0, tot_sent = 0, tot_mir = 0;
    long tot_it = 0;
    int tot_lat = 0;
    double min_tb_bler = 1.0, max_tb_bler = 0.0, sum_sq = 0.0;

    for (int s = 0; s < n_seeds; s++) {
        tot_tbs    += seeds[s].n_tbs;
        tot_cbs    += seeds[s].n_cbs;
        tot_tb_err += seeds[s].tb_errs;
        tot_cb_err += seeds[s].cb_errs;
        tot_fp_syn += seeds[s].fp_syn;
        tot_fp_crc += seeds[s].fp_crc;
        tot_sc_mis += seeds[s].scalar_mismatch;
        tot_sent   += seeds[s].sent_err;
        tot_mir    += seeds[s].mir_err;
        tot_it     += seeds[s].sum_iters;
        tot_lat    += seeds[s].lat_cnt;
        double sb = (double)seeds[s].tb_errs / (double)seeds[s].n_tbs;
        if (sb < min_tb_bler) min_tb_bler = sb;
        if (sb > max_tb_bler) max_tb_bler = sb;
        if (csv_seed) {
            fprintf(csv_seed, "%s,a100_tcm,%d,%d,%d,%d,%d/%d,%d,%d,%.2f,%d,%d,%d,%d,%.6f,%.6f,%.3f\n",
                    cs->name, cs->bg, cs->z, cs->k_pack, cs->C, cs->r_num, cs->r_den,
                    max_iters, early_stop, cs->ebno_db[snr_idx], s,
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

    printf("  %-16s EbN0=%4.2fdB I=%2d es=%d | TB_BLER=%.4f (%4d/%4d, seed=[%.3f..%.3f] sd=%.4f) | CB_BLER=%.4f (predTB=%.4f) | it=%5.2f | p50=%6.1f p99=%6.1f us/CB | fpS=%d fpC=%d scM=%d snt=%d mir=%d\n",
           cs->name, cs->ebno_db[snr_idx], max_iters, early_stop,
           tb_bler, tot_tb_err, tot_tbs, min_tb_bler, max_tb_bler, std_tb,
           cb_bler, pred_tb, avg_it, st.p50_us, st.p99_us,
           tot_fp_syn, tot_fp_crc, tot_sc_mis, tot_sent, tot_mir);
    fflush(stdout);

    if (csv_sum) {
        fprintf(csv_sum, "%s,a100_tcm,%d,%d,%d,%d,%d/%d,%d,%d,%.2f,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f,%d,%d,%d,%d,%d\n",
                cs->name, cs->bg, cs->z, cs->k_pack, cs->C, cs->r_num, cs->r_den,
                max_iters, early_stop, cs->ebno_db[snr_idx],
                tot_tbs, tot_cbs, tot_tb_err, tot_cb_err,
                tb_bler, min_tb_bler, max_tb_bler, std_tb, cb_bler, pred_tb,
                avg_it, st.p50_us, st.p99_us,
                tot_fp_syn, tot_fp_crc, tot_sc_mis, tot_sent, tot_mir);
        fflush(csv_sum);
    }
}

int main(int argc, char **argv) {
    int n_seeds = 5;
    int tbs_per_seed = 200;
    int n_threads = 4;
    const char *pkg = "/opt/oai/k3_port/verify_20261203/tongji-k3-vrb2-oai-wip-20261203";
    const char *sum_path  = "results/bler20_a100_summary.csv";
    const char *seed_path = "results/bler20_a100_per_seed.csv";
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
    if (n_threads > 8) n_threads = 8;

    /* Main thread registers on A100 cpu 8 briefly to open /dev/tcm cleanly */
    if (k3_reg_a100(8) != 0) { fprintf(stderr, "FATAL: main k3_reg_a100(8) failed\n"); return 2; }
    k3_tcm_t tcm = {-1, -1, NULL};
    if (k3_tcm_open(&tcm) != 0) { fprintf(stderr, "FATAL: k3_tcm_open failed\n"); return 2; }
    g_tcm_base = tcm.base;

    /* Load shipped BG1 f63 + BG1 d5_kp4 + new BG2 d5 */
    char pbuf[512];
    snprintf(pbuf, sizeof(pbuf), "%s/01_ldpc_a100_layered/oai_integration/libf63_ldpc_v1024_fast.so", pkg);
    void *h_f63 = dlopen(pbuf, RTLD_NOW | RTLD_LOCAL);
    if (!h_f63) { fprintf(stderr, "dlopen(%s) failed: %s\n", pbuf, dlerror()); return 2; }
    g_f63_prep = load_sym_so(h_f63, "f63_ldpc_v1024_fast_prepare_i8");
    g_f63_kern = load_sym_so(h_f63, "f63_ldpc_v1024_fast_kernel");
    g_f63_synd = load_sym_so(h_f63, "f63_ldpc_v1024_syndrome_ok");
    g_f63_exp  = load_sym_so(h_f63, "f63_ldpc_v1024_fast_export_packed");

    snprintf(pbuf, sizeof(pbuf), "%s/01_ldpc_a100_layered/libd5_ldpc_n1024.so", pkg);
    void *h_bg1 = dlopen(pbuf, RTLD_NOW | RTLD_LOCAL);
    if (!h_bg1) { fprintf(stderr, "dlopen(%s) failed: %s\n", pbuf, dlerror()); return 2; }
    int (*fill_bg1)(d5_ldpc_ops_t *) = load_sym_so(h_bg1, "d5_n1024_fill_ops");
    if (fill_bg1(&g_bg1_d5_ops) != 0) return 2;

    void *h_bg2 = dlopen("./libd5_bg2_n1024.so", RTLD_NOW | RTLD_LOCAL);
    if (!h_bg2) { fprintf(stderr, "dlopen(./libd5_bg2_n1024.so) failed: %s\n", dlerror()); return 2; }
    int (*fill_bg2)(d5_bg2_ops_t *) = load_sym_so(h_bg2, "d5_bg2_n1024_fill_ops");
    if (fill_bg2(&g_bg2_ops) != 0) return 2;

    /* Initialize BG1 & BG2 plans */
    char csv_p[512], leg_p[512], err[256] = {0};
    snprintf(csv_p, sizeof(csv_p), "%s/01_ldpc_a100_layered/oai_integration/data/5G_bg1.csv", pkg);
    snprintf(leg_p, sizeof(leg_p), "%s/01_ldpc_a100_layered/oai_integration/data/bg1_z384.h", pkg);
    if (t5q_graph_load(csv_p, leg_p, &g_bg1_graphs, err, sizeof(err)) != 0) {
        fprintf(stderr, "t5q_graph_load failed: %s\n", err); return 2;
    }
    const t5q_graph *g384 = t5q_graph_by_z(&g_bg1_graphs, 384);
    if (!g384 || f63_ldpc_fast_plan_init(&g_bg1_f63_plan, g384, T6Z_LSTRIDE(384), T6Z_RSTRIDE(384)) != 0) {
        fprintf(stderr, "f63_ldpc_fast_plan_init failed\n"); return 2;
    }
    if (d5_ldpc_plan_init(&g_bg1_kp4_plan, 32, 4) != 0 ||
        d5_ldpc_plan_init(&g_bg1_z32_1cb_plan, 32, 1) != 0 ||
        d5_bg2_plan_init(&g_bg2_z384_plan, 384, 1) != 0 ||
        d5_bg2_plan_init(&g_bg2_kp4_plan, 32, 4) != 0 ||
        d5_bg2_plan_init(&g_bg2_z32_1cb_plan, 32, 1) != 0) {
        fprintf(stderr, "plan_init failed\n"); return 2;
    }

    FILE *csv_sum = fopen(sum_path, "w");
    FILE *csv_seed = fopen(seed_path, "w");
    if (csv_sum)
        fprintf(csv_sum, "case,impl,bg,Z,k_pack,C,rate,I_max,early_stop,ebno_db,tot_tbs,tot_cbs,tb_errs,cb_errs,tb_bler,seed_min_bler,seed_max_bler,seed_std_bler,cb_bler,pred_tb_bler,avg_iters,p50_us_cb,p99_us_cb,fp_syn,fp_crc,scalar_mismatch,sent_err,mir_err\n");
    if (csv_seed)
        fprintf(csv_seed, "case,impl,bg,Z,k_pack,C,rate,I_max,early_stop,ebno_db,seed_idx,n_tbs,tb_errs,cb_errs,tb_bler,cb_bler,avg_iters\n");

    const int caps_full[4] = {5, 8, 10, 20};
    const int caps_kp4[3]  = {5, 10, 20};

    double t_start = f64_now_us();
    for (int ci = 0; ci < BLER20_NUM_CASES; ci++) {
        const bler20_case_t *cs = &BLER20_CASES[ci];
        if (only_case && strcmp(only_case, cs->name) != 0) continue;
        printf("\n=== CASE [%d/%d]: %s (BG%d Z=%d K_pack=%d C=%d K'=%d F=%d R=%d/%d, %d seeds x %d TBs = %d TBs/pt) ===\n",
               ci + 1, BLER20_NUM_CASES, cs->name, cs->bg, cs->z, cs->k_pack, cs->C,
               cs->kprime, bler20_kb(cs) * cs->z - cs->kprime, cs->r_num, cs->r_den,
               n_seeds, tbs_per_seed, n_seeds * tbs_per_seed);

        int n_caps = (cs->k_pack > 1) ? 3 : 4;
        const int *caps = (cs->k_pack > 1) ? caps_kp4 : caps_full;
        int default_es = (cs->bg == 1 && cs->k_pack > 1) ? 0 : 1;

        for (int si = 0; si < cs->n_snr; si++) {
            for (int ic = 0; ic < n_caps; ic++) {
                int cap = caps[ic];
                int audit = (cap == 20) ? 2 : 0; /* 2 multi-seg TBs = 2..16 CBs scalar audited per SNR at I=20 */
                run_point(cs, ci, si, cap, default_es, n_seeds, tbs_per_seed, n_threads, audit, csv_sum, csv_seed);
            }
            if (cs->run_es0_i20) {
                /* Fixed 20-iter (no early stop) oscillation/saturation check */
                run_point(cs, ci, si, 20, 0, n_seeds, tbs_per_seed, n_threads, 2, csv_sum, csv_seed);
            }
        }
    }
    double t_end = f64_now_us();
    printf("\nBLER20_A100 DONE in %.1f s\n", (t_end - t_start) * 1e-6);

    if (csv_sum) fclose(csv_sum);
    if (csv_seed) fclose(csv_seed);
    k3_tcm_close(&tcm);
    return 0;
}
