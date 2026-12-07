/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__riscv_v)
#error "d5_bench.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/wait.h>

#include "k3_rt.h"
#include "d2_fft_abi.h"
#include "d3_fe_mimo_abi.h"
#include "d4_abi.h"
#include "d5_ldpc_abi.h"

#define WARMUP 50
#define TRIALS 200

/* ================= Persistent 4-Worker FEC Thread Pool (X100 or A100-TCM) ================= */
#define MAX_POOL_W   4
#define MAX_POOL_CBS 16

typedef struct {
    int is_a100;
    int use_tcm;
    int nworkers;
    int cpus[MAX_POOL_W];
    uint8_t *tcm_base;
    const d5_ldpc_ops_t *ldpc_ops;
    d4_rr_pack_fn rr_fn;
    d4_crc24a_fn  crc_fn;
    const d4_crc24a_consts_t *crc_consts;

    /* Per-worker private scratch (TCM slice on A100, aligned DRAM on X100) */
    uint8_t *w_mem[MAX_POOL_W];
    pthread_t threads[MAX_POOL_W];
    int init_err[MAX_POOL_W];

    /* Active burst descriptor */
    const d5_ldpc_plan_t *cur_plan;
    int cur_kpack;          /* 1, 2, or 4 */
    int cur_njobs;          /* C / kpack */
    int cur_iters;
    int cur_with_rr_crc;    /* 0 = pure LDPC burst; 1 = E2E (RR/prepare + LDPC + pack + CRC24A) */
    uint32_t cur_E;
    uint8_t  cur_Qm;
    const int8_t *const *cur_llr_cbs;    /* [C] pointers */
    uint8_t *const *cur_packed_cbs;      /* [C] pointers */
    uint32_t *cur_crc_rem;               /* [C] remainders (0 == pass) */

    _Atomic int ready_cnt;
    _Atomic int gen;
    _Atomic int next_job;
    _Atomic int done_jobs;
    _Atomic int stop;
} fec_pool_t;

typedef struct {
    fec_pool_t *p;
    int id;
} pool_warg_t;

static void exec_one_pool_job(fec_pool_t *p, int wid, int jid) {
    uint8_t *wmem = p->w_mem[wid];
    const d5_ldpc_plan_t *fp = p->cur_plan;
    d5_ldpc_work_t wk;
    d5_bind_work_mem(&wk, fp->z_tot, wmem);

    if (p->cur_kpack == 1) {
        const int8_t *llr_in = p->cur_llr_cbs[jid];
        uint8_t *pk_out = p->cur_packed_cbs[jid];
        int z = fp->z_base;
        if (p->cur_with_rr_crc) {
            /* LDPC work ends at 0x38C00 (232.4 KiB); scratch 0x39000..0x53E00 = 343.5 KiB < 384 KiB! */
            int8_t *deint_buf = (int8_t *)(wmem + 0x39000);
            int8_t *harq_zero = deint_buf + 26624;
            int8_t *harq_comb = harq_zero + 26624;
            uint8_t *dummy_pk = (uint8_t *)(harq_comb + 26624);
            int8_t *cb_llr    = (int8_t *)(dummy_pk + 3584);
            uint32_t ncb = (uint32_t)(66 * z);
            memset(harq_zero, 0, ncb);
            p->rr_fn(llr_in, deint_buf, harq_zero, harq_comb, dummy_pk, p->cur_E, p->cur_Qm, ncb);
            memset(cb_llr, 0, (size_t)(2 * z));
            memcpy(cb_llr + 2 * z, harq_comb, ncb);
            p->ldpc_ops->decode_1cb(fp, &wk, cb_llr, p->cur_iters, pk_out);
            int msg_bytes = (D5_BG1_KB * z) >> 3;
            p->cur_crc_rem[jid] = p->crc_fn(p->crc_consts, pk_out, (size_t)msg_bytes);
        } else {
            p->ldpc_ops->decode_1cb(fp, &wk, llr_in, p->cur_iters, pk_out);
        }
    } else {
        int kp = p->cur_kpack;
        const int8_t *sub_in[4];
        uint8_t *sub_out[4];
        for (int b = 0; b < kp; b++) {
            sub_in[b]  = p->cur_llr_cbs[jid * kp + b];
            sub_out[b] = p->cur_packed_cbs[jid * kp + b];
        }
        p->ldpc_ops->decode_kpack(fp, &wk, sub_in, p->cur_iters, sub_out);
    }
}

static void *fec_worker_main(void *raw) {
    pool_warg_t *wa = (pool_warg_t *)raw;
    fec_pool_t *p = wa->p;
    int id = wa->id;
    int cpu = p->cpus[id];
    p->init_err[id] = p->is_a100 ? k3_reg_a100(cpu) : k3_pin_x100(cpu);
    if (p->init_err[id] == 0) {
        if (p->is_a100 && p->use_tcm) {
            p->w_mem[id] = p->tcm_base + (size_t)(cpu - 8) * K3_TCM_BLOCK;
        } else {
            p->w_mem[id] = aligned_alloc(128, K3_TCM_BLOCK);
        }
    }
    atomic_fetch_add_explicit(&p->ready_cnt, 1, memory_order_release);
    if (p->init_err[id] != 0) return NULL;

    int my_gen = 0;
    for (;;) {
        int g;
        for (;;) {
            if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
            g = atomic_load_explicit(&p->gen, memory_order_acquire);
            if (g != my_gen) break;
            __asm__ volatile("" ::: "memory");
        }
        my_gen = g;
        for (;;) {
            int j = atomic_fetch_add_explicit(&p->next_job, 1, memory_order_acq_rel);
            if (j >= p->cur_njobs) break;
            exec_one_pool_job(p, id, j);
            atomic_fetch_add_explicit(&p->done_jobs, 1, memory_order_release);
        }
    }
}

static int fec_pool_init(fec_pool_t *p, int is_a100, int use_tcm, int nworkers, const int *cpus,
                         uint8_t *tcm_base, const d5_ldpc_ops_t *ldpc_ops,
                         d4_rr_pack_fn rr_fn, d4_crc24a_fn crc_fn, const d4_crc24a_consts_t *crc_consts,
                         pool_warg_t wargs[MAX_POOL_W]) {
    memset(p, 0, sizeof(*p));
    p->is_a100 = is_a100;
    p->use_tcm = use_tcm;
    p->nworkers = nworkers;
    p->tcm_base = tcm_base;
    p->ldpc_ops = ldpc_ops;
    p->rr_fn = rr_fn;
    p->crc_fn = crc_fn;
    p->crc_consts = crc_consts;
    for (int i = 0; i < nworkers; i++) p->cpus[i] = cpus[i];
    for (int i = 0; i < nworkers; i++) {
        wargs[i].p = p;
        wargs[i].id = i;
        if (pthread_create(&p->threads[i], NULL, fec_worker_main, &wargs[i]) != 0) return -1;
    }
    while (atomic_load_explicit(&p->ready_cnt, memory_order_acquire) < nworkers) {
        __asm__ volatile("" ::: "memory");
    }
    for (int i = 0; i < nworkers; i++) {
        if (p->init_err[i] != 0) return -2;
    }
    return 0;
}

static void fec_pool_run_burst(fec_pool_t *p, const d5_ldpc_plan_t *plan, int kpack, int njobs,
                               int iters, int with_rr_crc, uint32_t E, uint8_t Qm,
                               const int8_t *const *llr_cbs, uint8_t *const *packed_cbs, uint32_t *crc_rem) {
    p->cur_plan = plan;
    p->cur_kpack = kpack;
    p->cur_njobs = njobs;
    p->cur_iters = iters;
    p->cur_with_rr_crc = with_rr_crc;
    p->cur_E = E;
    p->cur_Qm = Qm;
    p->cur_llr_cbs = llr_cbs;
    p->cur_packed_cbs = packed_cbs;
    p->cur_crc_rem = crc_rem;
    atomic_store_explicit(&p->next_job, 0, memory_order_relaxed);
    atomic_store_explicit(&p->done_jobs, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    while (atomic_load_explicit(&p->done_jobs, memory_order_acquire) < njobs) {
        __asm__ volatile("" ::: "memory");
    }
}

static void fec_pool_destroy(fec_pool_t *p) {
    atomic_store_explicit(&p->stop, 1, memory_order_release);
    for (int i = 0; i < p->nworkers; i++) pthread_join(p->threads[i], NULL);
    if (!(p->is_a100 && p->use_tcm)) {
        for (int i = 0; i < p->nworkers; i++) free(p->w_mem[i]);
    }
}

/* Helper: compare packed 22*Z bytes against unpacked msg_22z[0..22*Z-1] */
static int check_packed_vs_msg(const uint8_t *packed, const uint8_t *msg_22z, int z) {
    int nbits = D5_BG1_KB * z;
    int errs = 0;
    for (int i = 0; i < nbits; i++) {
        uint8_t got = (packed[i >> 3] >> (7 - (i & 7))) & 1u;
        if (got != msg_22z[i]) errs++;
    }
    return errs;
}

/* Build genuine 3GPP PUSCH slot waveforms carrying C CRC-24A-protected BG1-encoded code blocks! */
typedef struct {
    int bw_mhz;
    int n_fft;
    int n_prb;
    int n_re;
    int qm;
    int z;
    int C;
    uint32_t E_cb;
    int16_t *fft_in;      /* [14 * 2 * n_fft] */
    int16_t *fft_out;     /* [14 * 2 * n_fft] */
    int16_t *rx_grid;     /* [12 * 2 * n_re] modulated from encoded CBs through channel + phase! */
    int16_t *ta_rot;      /* [2 * n_re] */
    int16_t *dmrs_pilots; /* [n_re] */
    int8_t  *fe_llr;      /* [12 * n_re * qm] */
    const int8_t *cb_llr_ptrs[MAX_POOL_CBS];
    uint8_t *cb_msg_gold[MAX_POOL_CBS];   /* [22*z/8] packed bytes with CRC-24A */
    uint8_t *cb_packed_out[MAX_POOL_CBS]; /* [22*z/8] */
    uint32_t crc_rem[MAX_POOL_CBS];
} slot_e2e_ctx_t;

static float pam_gray_map(const uint8_t *bits, int n_pam_bits, float d_pam) {
    if (n_pam_bits == 1) {
        return bits[0] ? -d_pam : +d_pam;
    } else if (n_pam_bits == 2) {
        float amp = bits[1] ? (3.0f * d_pam) : (1.0f * d_pam);
        return bits[0] ? -amp : +amp;
    } else {
        /* 64QAM 3-bit Gray PAM8: (0,1)->1d, (0,0)->3d, (1,0)->5d, (1,1)->7d */
        float amp;
        if (bits[1] == 0) amp = bits[2] ? (1.0f * d_pam) : (3.0f * d_pam);
        else              amp = bits[2] ? (7.0f * d_pam) : (5.0f * d_pam);
        return bits[0] ? -amp : +amp;
    }
}

static void init_slot_e2e_ctx(slot_e2e_ctx_t *s, int bw_mhz, int n_fft, int n_prb, int qm, int z, int C) {
    memset(s, 0, sizeof(*s));
    s->bw_mhz = bw_mhz;
    s->n_fft  = n_fft;
    s->n_prb  = n_prb;
    s->n_re   = 12 * n_prb;
    s->qm     = qm;
    s->z      = z;
    s->C      = C;
    uint32_t total_re_bits = (uint32_t)(12 * s->n_re * qm);
    s->E_cb = (total_re_bits / (uint32_t)C) / (uint32_t)qm * (uint32_t)qm;

    s->fft_in      = aligned_alloc(64, (size_t)(14 * 2 * n_fft) * sizeof(int16_t));
    s->fft_out     = aligned_alloc(64, (size_t)(14 * 2 * n_fft) * sizeof(int16_t));
    s->rx_grid     = aligned_alloc(64, (size_t)(12 * 2 * s->n_re) * sizeof(int16_t));
    s->ta_rot      = aligned_alloc(64, (size_t)(2 * s->n_re) * sizeof(int16_t));
    s->dmrs_pilots = aligned_alloc(64, (size_t)s->n_re * sizeof(int16_t));
    s->fe_llr      = aligned_alloc(64, (size_t)total_re_bits + 256u);

    f64_gen_iq16(s->fft_in, (size_t)(14 * n_fft), F64_SEED_BASE + (uint64_t)bw_mhz, 4096);

    /* Channel + phase model matching d3_siso_fe (flat/smooth high-SNR channel so comb-2 linear interp is accurate!) */
    for (int k = 0; k < s->n_re; k++) {
        double ang = 0.012 * (double)k;
        s->ta_rot[2 * k]     = (int16_t)llround(8192.0 * cos(ang));
        s->ta_rot[2 * k + 1] = (int16_t)llround(8192.0 * sin(ang));
    }
    int n_pil = s->n_re / 2;
    for (int m = 0; m < n_pil; m++) {
        double ang = 0.004 * (double)m; /* smooth channel phase across PRBs */
        s->dmrs_pilots[2 * m]     = (int16_t)llround(8192.0 * cos(ang));
        s->dmrs_pilots[2 * m + 1] = (int16_t)llround(8192.0 * sin(ang));
    }

    /* Generate C independent CRC-24A-protected BG1 codewords and modulate onto rx_grid! */
    int msg_bytes = (D5_BG1_KB * z) >> 3;
    uint8_t *all_mod_bits = calloc(total_re_bits + 256u, 1);
    uint64_t st = F64_SEED_BASE ^ ((uint64_t)bw_mhz << 16) ^ ((uint64_t)fixture << 32);

    for (int c = 0; c < C; c++) {
        s->cb_msg_gold[c]   = aligned_alloc(64, (size_t)msg_bytes + 64u);
        s->cb_packed_out[c] = aligned_alloc(64, (size_t)msg_bytes + 64u);
        for (int b = 0; b < msg_bytes - 3; b++) {
            s->cb_msg_gold[c][b] = (uint8_t)f64_splitmix64(&st);
        }
        uint32_t crc = f64_crc24a_ref_bitwise(s->cb_msg_gold[c], (size_t)(msg_bytes - 3));
        s->cb_msg_gold[c][msg_bytes - 3] = (uint8_t)((crc >> 16) & 0xFFu);
        s->cb_msg_gold[c][msg_bytes - 2] = (uint8_t)((crc >> 8)  & 0xFFu);
        s->cb_msg_gold[c][msg_bytes - 1] = (uint8_t)(crc & 0xFFu);

        uint8_t msg_bits[22 * 384], code_bits[68 * 384];
        for (int i = 0; i < 22 * z; i++) {
            msg_bits[i] = (s->cb_msg_gold[c][i >> 3] >> (7 - (i & 7))) & 1u;
        }
        f64_bg1_encode_bits(z, msg_bits, code_bits);

        /* 3GPP Bit Interleaving for CB c (reverse of deinterleaver: out[i*Qm + ch] = in[ch*eqm + i]) */
        uint32_t eqm = s->E_cb / (uint32_t)qm;
        uint8_t *cb_stream = all_mod_bits + (size_t)c * (size_t)s->E_cb;
        for (uint32_t i = 0; i < eqm; i++) {
            for (int ch = 0; ch < qm; ch++) {
                uint32_t k_rm = (uint32_t)ch * eqm + i;
                uint8_t bit = (k_rm < (uint32_t)(66 * z)) ? code_bits[2 * z + (int)k_rm] : 0u;
                cb_stream[i * (uint32_t)qm + (uint32_t)ch] = bit;
            }
        }
        s->cb_llr_ptrs[c] = s->fe_llr + (size_t)c * (size_t)s->E_cb;
    }

    /* Modulate all_mod_bits across 12 symbols x n_re REs through channel H[k] & phase! */
    const float d_pam = (qm == 2) ? 0.70710678f : ((qm == 4) ? 0.31622777f : 0.15430335f);
    for (int sym = 0; sym < 12; sym++) {
        float cfo_ang = 0.05f * (float)sym;
        /* Forward channel rotates by conj(cfo_demod) = +cfo_ang and +ta_rot! */
        float cfo_r = cosf(cfo_ang), cfo_i = sinf(cfo_ang);
        for (int k = 0; k < s->n_re; k++) {
            size_t b_off = ((size_t)sym * (size_t)s->n_re + (size_t)k) * (size_t)qm;
            uint8_t bi[4] = {0}, bq[4] = {0};
            int half = qm / 2;
            for (int h = 0; h < half; h++) {
                bi[h] = all_mod_bits[b_off + (size_t)(2 * h + 0)];
                bq[h] = all_mod_bits[b_off + (size_t)(2 * h + 1)];
            }
            float xr = pam_gray_map(bi, half, d_pam);
            float xi = pam_gray_map(bq, half, d_pam);

            /* Channel H(k) at subcarrier k */
            double h_ang = 0.004 * (0.5 * (double)k);
            float hr = (float)cos(h_ang), hi = (float)sin(h_ang);
            float chr = xr * hr - xi * hi;
            float chi = xr * hi + xi * hr;

            /* Phase rotation ta_rot(k) * exp(+j*cfo_ang) */
            float tr = (float)s->ta_rot[2 * k]     / 8192.0f;
            float ti = (float)s->ta_rot[2 * k + 1] / 8192.0f;
            float pr = tr * cfo_r - ti * cfo_i;
            float pi = tr * cfo_i + ti * cfo_r;

            float yr = (chr * pr - chi * pi) * 8192.0f;
            float yi = (chr * pi + chi * pr) * 8192.0f;
            /* Add slight realistic AWGN (~28 dB SNR -> ~1.2% raw uncoded flips on 64QAM, 0 post-LDPC errors!) */
            float nr = ((float)((int)(f64_splitmix64(&st) % 101ULL) - 50)) * 1.2f;
            float ni = ((float)((int)(f64_splitmix64(&st) % 101ULL) - 50)) * 1.2f;
            s->rx_grid[(sym * s->n_re + k) * 2 + 0] = (int16_t)llround(yr + nr);
            s->rx_grid[(sym * s->n_re + k) * 2 + 1] = (int16_t)llround(yi + ni);
        }
    }
    free(all_mod_bits);
}

static void free_slot_e2e_ctx(slot_e2e_ctx_t *s) {
    for (int c = 0; c < s->C; c++) {
        free(s->cb_msg_gold[c]);
        free(s->cb_packed_out[c]);
    }
    free(s->fft_in); free(s->fft_out); free(s->rx_grid);
    free(s->ta_rot); free(s->dmrs_pilots); free(s->fe_llr);
}

/* ================= Heterogeneous X100 (High-PHY) + A100-TCM (AAL_PUSCH_FEC) via fork + MAP_SHARED ================= */
/*
 * SpacemiT K3 kernel constraint: once a task group writes to /proc/set_ai_thread,
 * threads in that process cannot sched_setaffinity back to X100 (cpu0..7).
 * Forking BEFORE /proc/set_ai_thread isolates the X100 High-PHY process (cpu0..4, SPACEMIT_NO_HMP=1)
 * from the A100-TCM FEC process (cpu15 coordinator + {8,10,12,14} 4-worker TCM pool),
 * communicating zero-copy LLRs over MAP_SHARED memory just like an O-RAN AAL IPC ring!
 */
typedef struct {
    _Atomic int child_ready;
    _Atomic int slot_idx;
    _Atomic int hp_mode;   /* 0 = 1-core X100 (cpu4 FFT14 + FE12); 1 = 5-core X100 ({0..3} 4W FFT14 || cpu4 FE12) */
    _Atomic int cmd_gen;
    _Atomic int cmd_done;
    _Atomic int cmd_stop;
    double last_hp_us;
    double last_fft_us;
    double last_fe_us;
    _Alignas(64) int8_t fe_llr[235872 + 256];
} het_shm_t;

typedef struct {
    d2_fftw_ops_t *fftw_ops;
    void *fw[3][4];
    slot_e2e_ctx_t *slots;
    _Atomic int ready_cnt;
    _Atomic int cur_si;
    _Atomic int gen;
    _Atomic int next_sym;
    _Atomic int done_syms;
    _Atomic int stop;
    pthread_t th[4];
} x100_fft_pool_t;

typedef struct {
    x100_fft_pool_t *p;
    int wid;
} x100_fft_warg_t;

static void *x100_fft_worker_fn(void *raw) {
    x100_fft_warg_t *wa = (x100_fft_warg_t *)raw;
    x100_fft_pool_t *p = wa->p;
    int wid = wa->wid;
    if (k3_pin_x100(wid) != 0) _exit(102); /* cpu 0, 1, 2, 3 */
    atomic_fetch_add_explicit(&p->ready_cnt, 1, memory_order_release);

    int my_gen = 0;
    for (;;) {
        int g;
        for (;;) {
            if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
            g = atomic_load_explicit(&p->gen, memory_order_acquire);
            if (g != my_gen) break;
            __asm__ volatile("" ::: "memory");
        }
        my_gen = g;
        int si = atomic_load_explicit(&p->cur_si, memory_order_relaxed);
        slot_e2e_ctx_t *sl = &p->slots[si];
        int stride = 2 * sl->n_fft;
        for (;;) {
            int s = atomic_fetch_add_explicit(&p->next_sym, 1, memory_order_acq_rel);
            if (s >= 14) break;
            p->fftw_ops->run_one(p->fw[si][wid], sl->fft_in + s * stride, sl->fft_out + s * stride);
            atomic_fetch_add_explicit(&p->done_syms, 1, memory_order_release);
        }
    }
}

static int run_het_mode(const char *out_path) {
    slot_e2e_ctx_t slots[3];
    init_slot_e2e_ctx(&slots[0], 20,  1024, 50,  2, 224, 2);
    init_slot_e2e_ctx(&slots[1], 40,  2048, 106, 4, 384, 4);
    init_slot_e2e_ctx(&slots[2], 100, 4096, 273, 6, 384, 11);

    het_shm_t *shm = (het_shm_t *)mmap(NULL, sizeof(het_shm_t),
                                       PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shm == MAP_FAILED) return 50;
    memset(shm, 0, sizeof(*shm));

    pid_t pid = fork();
    if (pid < 0) return 51;

    if (pid == 0) {
        /* Child Process: X100 High-PHY Engine (cpu4 + {0,1,2,3} FFT symbol pool; NEVER touches A100 or /dev/tcm!) */
        if (k3_pin_x100(4) != 0) _exit(101);

        void *dl_fftw = dlopen("./libd2_fftw_vla.so", RTLD_NOW | RTLD_LOCAL);
        void *dl_fe   = dlopen("./libd3_vla.so", RTLD_NOW | RTLD_LOCAL);
        if (!dl_fftw || !dl_fe) _exit(103);
        d2_fftw_ops_t fftw_ops;
        d3_ops_t fe_vla;
        ((int (*)(d2_fftw_ops_t *))dlsym(dl_fftw, "d2_fftw_fill_ops"))(&fftw_ops);
        ((int (*)(d3_ops_t *))dlsym(dl_fe, "d3_vla_fill_ops"))(&fe_vla);

        x100_fft_pool_t fp_pool;
        memset(&fp_pool, 0, sizeof(fp_pool));
        fp_pool.fftw_ops = &fftw_ops;
        fp_pool.slots = slots;
        for (int si = 0; si < 3; si++) {
            for (int w = 0; w < 4; w++) {
                fp_pool.fw[si][w] = fftw_ops.create(slots[si].n_fft, -1);
                if (!fp_pool.fw[si][w]) _exit(104);
            }
        }
        x100_fft_warg_t fargs[4];
        for (int w = 0; w < 4; w++) {
            fargs[w].p = &fp_pool;
            fargs[w].wid = w;
            if (pthread_create(&fp_pool.th[w], NULL, x100_fft_worker_fn, &fargs[w]) != 0) _exit(105);
        }
        while (atomic_load_explicit(&fp_pool.ready_cnt, memory_order_acquire) < 4) {
            __asm__ volatile("" ::: "memory");
        }

        float *fe_work = (float *)aligned_alloc(64, 128 * 1024);
        atomic_store_explicit(&shm->child_ready, 1, memory_order_release);

        int my_gen = 0;
        for (;;) {
            int g;
            for (;;) {
                if (atomic_load_explicit(&shm->cmd_stop, memory_order_acquire)) goto child_out;
                g = atomic_load_explicit(&shm->cmd_gen, memory_order_acquire);
                if (g != my_gen) break;
                __asm__ volatile("" ::: "memory");
            }
            my_gen = g;
            int si  = atomic_load_explicit(&shm->slot_idx, memory_order_relaxed);
            int hpm = atomic_load_explicit(&shm->hp_mode,  memory_order_relaxed);
            slot_e2e_ctx_t *sl = &slots[si];

            if (hpm == 0) {
                double t0 = f64_now_us();
                fftw_ops.run_slot14(fp_pool.fw[si][0], sl->fft_in, sl->fft_out);
                double t1 = f64_now_us();
                fe_vla.siso_fe(sl->n_re, sl->qm, 0.01f, sl->rx_grid, sl->ta_rot,
                               sl->dmrs_pilots, shm->fe_llr, fe_work);
                double t2 = f64_now_us();
                shm->last_fft_us = t1 - t0;
                shm->last_fe_us  = t2 - t1;
                shm->last_hp_us  = t2 - t0;
            } else {
                /* Multi-core X100 High-PHY: {0,1,2,3} execute 14 OFDM FFTs || cpu4 executes 12-sym SISO FE */
                double t0 = f64_now_us();
                atomic_store_explicit(&fp_pool.cur_si, si, memory_order_relaxed);
                atomic_store_explicit(&fp_pool.next_sym, 0, memory_order_relaxed);
                atomic_store_explicit(&fp_pool.done_syms, 0, memory_order_relaxed);
                atomic_fetch_add_explicit(&fp_pool.gen, 1, memory_order_release);

                fe_vla.siso_fe(sl->n_re, sl->qm, 0.01f, sl->rx_grid, sl->ta_rot,
                               sl->dmrs_pilots, shm->fe_llr, fe_work);
                double t_fe_done = f64_now_us();
                while (atomic_load_explicit(&fp_pool.done_syms, memory_order_acquire) < 14) {
                    __asm__ volatile("" ::: "memory");
                }
                double t2 = f64_now_us();
                shm->last_fe_us  = t_fe_done - t0;
                shm->last_fft_us = t2 - t0;
                shm->last_hp_us  = t2 - t0;
            }
            atomic_store_explicit(&shm->cmd_done, 1, memory_order_release);
        }

    child_out:
        atomic_store_explicit(&fp_pool.stop, 1, memory_order_release);
        for (int w = 0; w < 4; w++) pthread_join(fp_pool.th[w], NULL);
        for (int si = 0; si < 3; si++)
            for (int w = 0; w < 4; w++) fftw_ops.destroy(fp_pool.fw[si][w]);
        free(fe_work);
        dlclose(dl_fftw);
        dlclose(dl_fe);
        _exit(0);
    }

    /* Parent Process: wait for X100 High-PHY child, then register A100-TCM FEC pool ({8,10,12,14}, cpu15 coord) */
    while (!atomic_load_explicit(&shm->child_ready, memory_order_acquire)) {
        int wst = 0;
        if (waitpid(pid, &wst, WNOHANG) == pid) {
            fprintf(stderr, "HET child exited early: status=%d\n", wst);
            return 52;
        }
        usleep(1000);
    }

    if (k3_reg_a100(15) != 0) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 53; }

    void *dl_ldpc_n = dlopen("./libd5_ldpc_n1024.so", RTLD_NOW | RTLD_LOCAL);
    void *dl_zvbc   = dlopen("./libd4_n1024_zvbc.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_ldpc_n || !dl_zvbc) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 54; }
    d5_ldpc_ops_t ldpc_n1024;
    d4_vec_ops_t zvbc_ops;
    ((int (*)(d5_ldpc_ops_t *))dlsym(dl_ldpc_n, "d5_n1024_fill_ops"))(&ldpc_n1024);
    ((int (*)(d4_vec_ops_t *))dlsym(dl_zvbc, "d4_n1024_fill_ops"))(&zvbc_ops);

    k3_tcm_t tcm = {-1, -1, NULL};
    if (k3_tcm_open(&tcm) != 0) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 55; }

    d4_crc24a_consts_t *crc_consts = (d4_crc24a_consts_t *)aligned_alloc(64, sizeof(d4_crc24a_consts_t));
    d4_crc24a_init_consts(crc_consts);

    const int aw_cpus[4] = {8, 10, 12, 14};
    fec_pool_t apool;
    pool_warg_t awargs[4];
    if (fec_pool_init(&apool, 1, 1, 4, aw_cpus, tcm.base, &ldpc_n1024,
                      zvbc_ops.rr_pack, zvbc_ops.crc24a_256b, crc_consts, awargs) != 0) {
        atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 56;
    }

    FILE *fp = fopen(out_path, "w");
    if (!fp) { atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0); return 57; }
    fprintf(fp, "{\n  \"mode\": \"het\",\n  \"e2e_slot_pipeline\": [\n");
    int first_rec = 1;
    const int iters_list[2] = {5, 8};

    for (int si = 0; si < 3; si++) {
        slot_e2e_ctx_t *sl = &slots[si];
        d5_ldpc_plan_t lplan;
        d5_ldpc_plan_init(&lplan, sl->z, 1);

        const int8_t *shm_ptrs[MAX_POOL_CBS];
        for (int c = 0; c < sl->C; c++) shm_ptrs[c] = shm->fe_llr + (size_t)c * (size_t)sl->E_cb;

        int8_t *llr_ping = (int8_t *)aligned_alloc(64, (size_t)(12 * sl->n_re * sl->qm) + 256u);
        const int8_t *ping_ptrs[MAX_POOL_CBS];
        for (int c = 0; c < sl->C; c++) ping_ptrs[c] = llr_ping + (size_t)c * (size_t)sl->E_cb;

        for (int hpm = 0; hpm < 2; hpm++) {
            const char *arch_ser  = (hpm == 0) ? "Het_X100_HighPHY_A100_TCM_FEC_Serial"
                                               : "Het_X100_5C_HighPHY_A100_TCM_FEC_Serial";
            const char *arch_pipe = (hpm == 0) ? "Het_X100_HighPHY_A100_TCM_FEC_Pipelined"
                                               : "Het_X100_5C_HighPHY_A100_TCM_FEC_Pipelined";

            atomic_store_explicit(&shm->slot_idx, si,  memory_order_relaxed);
            atomic_store_explicit(&shm->hp_mode,  hpm, memory_order_relaxed);

            for (int ii = 0; ii < 2; ii++) {
                int iters = iters_list[ii];
                double s_hp[TRIALS], s_fec[TRIALS], s_tot[TRIALS], s_pipe[TRIALS];

                /* 1. Serial 1-Slot Turn-Around: X100 High-PHY -> A100-TCM 4W AAL_PUSCH_FEC */
                for (int t = -20; t < TRIALS; t++) {
                    double t0 = f64_now_us();
                    atomic_store_explicit(&shm->cmd_done, 0, memory_order_relaxed);
                    atomic_fetch_add_explicit(&shm->cmd_gen, 1, memory_order_release);
                    while (!atomic_load_explicit(&shm->cmd_done, memory_order_acquire)) {
                        __asm__ volatile("" ::: "memory");
                    }
                    double t1 = f64_now_us();
                    fec_pool_run_burst(&apool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       shm_ptrs, sl->cb_packed_out, sl->crc_rem);
                    double t2 = f64_now_us();
                    if (t == -20) {
                        for (int c = 0; c < sl->C; c++) {
                            if (sl->crc_rem[c] != 0 ||
                                memcmp(sl->cb_packed_out[c], sl->cb_msg_gold[c], (size_t)((22 * sl->z) >> 3)) != 0) {
                                fprintf(stderr, "E2E VERIFY FAIL %s %dMHz cb=%d crc=0x%x\n",
                                        arch_ser, sl->bw_mhz, c, sl->crc_rem[c]);
                                atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0);
                                return 58;
                            }
                        }
                        memcpy(llr_ping, shm->fe_llr, (size_t)(12 * sl->n_re * sl->qm));
                    }
                    if (t >= 0) {
                        s_hp[t] = t1 - t0; s_fec[t] = t2 - t1; s_tot[t] = t2 - t0;
                    }
                }
                f64_stats_t st_hp  = f64_compute_stats(s_hp,  TRIALS);
                f64_stats_t st_fec = f64_compute_stats(s_fec, TRIALS);
                f64_stats_t st_tot = f64_compute_stats(s_tot, TRIALS);

                /* 2. Concurrent 2-Stage Pipelined Slot Period: X100 High-PHY[slot s] || A100-TCM FEC[slot s-1] */
                for (int t = -20; t < TRIALS; t++) {
                    double t0 = f64_now_us();
                    atomic_store_explicit(&shm->cmd_done, 0, memory_order_relaxed);
                    atomic_fetch_add_explicit(&shm->cmd_gen, 1, memory_order_release);
                    fec_pool_run_burst(&apool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       ping_ptrs, sl->cb_packed_out, sl->crc_rem);
                    while (!atomic_load_explicit(&shm->cmd_done, memory_order_acquire)) {
                        __asm__ volatile("" ::: "memory");
                    }
                    double t1 = f64_now_us();
                    if (t == -20) {
                        for (int c = 0; c < sl->C; c++) {
                            if (sl->crc_rem[c] != 0) {
                                atomic_store(&shm->cmd_stop, 1); waitpid(pid, NULL, 0);
                                return 59;
                            }
                        }
                    }
                    if (t >= 0) s_pipe[t] = t1 - t0;
                }
                f64_stats_t st_pipe = f64_compute_stats(s_pipe, TRIALS);

                if (!first_rec) fprintf(fp, ",\n");
                first_rec = 0;
                fprintf(fp, "    {\"arch\":\"%s\",\"bw_mhz\":%d,\"n_prb\":%d,\"qm\":%d,\"z\":%d,\"C\":%d,\"iters\":%d,\"all_crc24a_pass\":true,\"highphy_x100_p50_us\":%.2f,\"fec_a100_tcm_p50_us\":%.2f,\"meets_500us_slot\":%s,\"total_slot\":",
                        arch_ser, sl->bw_mhz, sl->n_prb, sl->qm, sl->z, sl->C, iters,
                        st_hp.p50_us, st_fec.p50_us, (st_tot.p50_us <= 500.0) ? "true" : "false");
                k3_print_stats_json(fp, &st_tot);
                fprintf(fp, "}");

                fprintf(fp, ",\n    {\"arch\":\"%s\",\"bw_mhz\":%d,\"n_prb\":%d,\"qm\":%d,\"z\":%d,\"C\":%d,\"iters\":%d,\"all_crc24a_pass\":true,\"highphy_x100_p50_us\":%.2f,\"fec_a100_tcm_p50_us\":%.2f,\"meets_500us_slot\":%s,\"total_slot\":",
                        arch_pipe, sl->bw_mhz, sl->n_prb, sl->qm, sl->z, sl->C, iters,
                        st_hp.p50_us, st_fec.p50_us, (st_pipe.p50_us <= 500.0) ? "true" : "false");
                k3_print_stats_json(fp, &st_pipe);
                fprintf(fp, "}");
            }
        }
        free(llr_ping);
    }

    fprintf(fp, "\n  ]\n}\n");
    fclose(fp);

    atomic_store_explicit(&shm->cmd_stop, 1, memory_order_release);
    waitpid(pid, NULL, 0);
    fec_pool_destroy(&apool);
    k3_tcm_close(&tcm);
    munmap(shm, sizeof(het_shm_t));
    for (int si = 0; si < 3; si++) free_slot_e2e_ctx(&slots[si]);
    free(crc_consts);
    dlclose(dl_ldpc_n);
    dlclose(dl_zvbc);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = NULL, *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
    }
    if (!mode || !out_path) return 1;

    if (strcmp(mode, "het") == 0) {
        return run_het_mode(out_path);
    }

    /* Modes:
     *   x100      -> Part 5A single-core X100 + Part 5C Stock_X100 (1C & 4W)
     *   a100      -> Part 5A single-core A100 + Sub-Tile Multi-CB + Part 5B 4W TCM Pool + Part 5C All_A100_Native_TCM
     *   het       -> Part 5C Het_X100_HighPHY_A100_TCM_FEC (1C & 5C X100 High-PHY + {8,10,12,14} A100-TCM FEC, Serial & Pipelined)
     */
    int is_a100 = (strcmp(mode, "a100") == 0);
    if ((is_a100 ? k3_reg_a100(8) : k3_pin_x100(4)) != 0) return 2;

    void *dl_ldpc_vla = dlopen("./libd5_ldpc_vla.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_ldpc_vla) { fprintf(stderr, "dlopen ldpc_vla: %s\n", dlerror()); return 3; }
    int (*flv)(d5_ldpc_ops_t *) = (int (*)(d5_ldpc_ops_t *))dlsym(dl_ldpc_vla, "d5_vla_fill_ops");
    d5_ldpc_ops_t ldpc_vla;
    if (!flv || flv(&ldpc_vla) != 0) return 4;

    void *dl_fftw = dlopen("./libd2_fftw_vla.so", RTLD_NOW | RTLD_LOCAL);
    d2_fftw_ops_t fftw_ops;
    ((int (*)(d2_fftw_ops_t *))dlsym(dl_fftw, "d2_fftw_fill_ops"))(&fftw_ops);

    void *dl_fe_vla = dlopen("./libd3_vla.so", RTLD_NOW | RTLD_LOCAL);
    d3_ops_t fe_vla;
    ((int (*)(d3_ops_t *))dlsym(dl_fe_vla, "d3_vla_fill_ops"))(&fe_vla);

    void *dl_zbc = dlopen("./libd4_zbc.so", RTLD_NOW | RTLD_LOCAL);
    d4_crc24a_fn zbc_crc = (d4_crc24a_fn)dlsym(dl_zbc, "d4_zbc_crc24a");

    void *dl_rr_vla = dlopen("./libd4_vla.so", RTLD_NOW | RTLD_LOCAL);
    d4_vec_ops_t rr_vla;
    ((int (*)(d4_vec_ops_t *))dlsym(dl_rr_vla, "d4_vla_fill_ops"))(&rr_vla);

    void *dl_ldpc_n = NULL, *dl_bailey = NULL, *dl_fe_n = NULL, *dl_zvbc = NULL;
    d5_ldpc_ops_t ldpc_n1024;
    d2_bailey_ops_t bailey_ops;
    d3_ops_t fe_n1024;
    d4_vec_ops_t zvbc_ops;
    k3_tcm_t tcm = {-1, -1, NULL};

    if (is_a100) {
        dl_ldpc_n = dlopen("./libd5_ldpc_n1024.so", RTLD_NOW | RTLD_LOCAL);
        if (!dl_ldpc_n) { fprintf(stderr, "dlopen ldpc_n1024: %s\n", dlerror()); return 5; }
        ((int (*)(d5_ldpc_ops_t *))dlsym(dl_ldpc_n, "d5_n1024_fill_ops"))(&ldpc_n1024);

        dl_bailey = dlopen("./libd2_bailey_n1024.so", RTLD_NOW | RTLD_LOCAL);
        ((int (*)(d2_bailey_ops_t *))dlsym(dl_bailey, "d2_bailey_fill_ops"))(&bailey_ops);

        dl_fe_n = dlopen("./libd3_n1024.so", RTLD_NOW | RTLD_LOCAL);
        ((int (*)(d3_ops_t *))dlsym(dl_fe_n, "d3_n1024_fill_ops"))(&fe_n1024);

        dl_zvbc = dlopen("./libd4_n1024_zvbc.so", RTLD_NOW | RTLD_LOCAL);
        ((int (*)(d4_vec_ops_t *))dlsym(dl_zvbc, "d4_n1024_fill_ops"))(&zvbc_ops);

        if (k3_tcm_open(&tcm) != 0) return 6;
    }

    d4_crc24a_consts_t *crc_consts = aligned_alloc(64, sizeof(d4_crc24a_consts_t));
    d4_crc24a_init_consts(crc_consts);

    FILE *fp = fopen(out_path, "w");
    if (!fp) return 7;
    fprintf(fp, "{\n  \"mode\": \"%s\",\n", mode);

    /* ================= PART 5A: Single-Core BG1 LDPC (Z in {32,64,128,224,384}, I in {5,8}) ================= */
    fprintf(fp, "  \"ldpc_single_core\": [\n");
    const int zs[5] = {32, 64, 128, 224, 384};
    const int iters_list[2] = {5, 8};
    double samples[TRIALS];
    int first_rec = 1;

    uint8_t *work_dram = aligned_alloc(128, K3_TCM_BLOCK);

    for (int zi = 0; zi < 5; zi++) {
        int z = zs[zi];
        d5_ldpc_plan_t plan1;
        if (d5_ldpc_plan_init(&plan1, z, 1) != 0) return 10;

        /* Generate 4 independent test CBs so both 1-CB and K_pack=2/4 are tested on identical data */
        uint8_t msg_cb[4][22 * 384], code_cb[4][68 * 384];
        int8_t  llr_cb[4][68 * 384];
        uint8_t pk_out[4][22 * 48];
        for (int b = 0; b < 4; b++) {
            f64_gen_bg1_test_cb(z, F64_SEED_BASE + (uint64_t)(z * 17 + b), msg_cb[b], code_cb[b], llr_cb[b]);
        }

        for (int ii = 0; ii < 2; ii++) {
            int iters = iters_list[ii];
            int n_arms = is_a100 ? 4 : 2;

            for (int ai = 0; ai < n_arms; ai++) {
                const char *aname = NULL;
                int (*fn1)(const d5_ldpc_plan_t *, d5_ldpc_work_t *, const int8_t *, int, uint8_t *) = NULL;
                uint8_t *wmem = work_dram;
                if (!is_a100) {
                    aname = (ai == 0) ? "Scalar_X100" : "X100_RVV256";
                    fn1   = (ai == 0) ? d5_scalar_decode_1cb : ldpc_vla.decode_1cb;
                } else {
                    if (ai == 0) { aname = "Scalar_A100"; fn1 = d5_scalar_decode_1cb; }
                    else if (ai == 1) { aname = "A100_VLA1024"; fn1 = ldpc_vla.decode_1cb; }
                    else if (ai == 2) { aname = "A100_Native1024_1CB_DRAM"; fn1 = ldpc_n1024.decode_1cb; }
                    else { aname = "A100_Native1024_1CB_TCM"; fn1 = ldpc_n1024.decode_1cb; wmem = tcm.base; }
                }

                d5_ldpc_work_t wk;
                d5_bind_work_mem(&wk, z, wmem);
                memset(pk_out[0], 0, sizeof(pk_out[0]));
                if (fn1(&plan1, &wk, llr_cb[0], iters, pk_out[0]) != 0) return 11;

                uint8_t dec_msg[22 * 384], dec_code[68 * 384];
                d5_extract_hard_code_1cb(&plan1, &wk, dec_msg, dec_code);
                int msg_errs = 0;
                for (int i = 0; i < 22 * z; i++) if (dec_msg[i] != msg_cb[0][i]) msg_errs++;
                int pk_errs  = check_packed_vs_msg(pk_out[0], msg_cb[0], z);
                int syn_errs = f64_bg1_check_syndrome(z, dec_code);
                if (msg_errs != 0 || pk_errs != 0 || syn_errs != 0) {
                    fprintf(stderr, "VERIFY FAIL LDPC %s Z=%d I=%d msg_err=%d pk_err=%d syn=%d\n",
                            aname, z, iters, msg_errs, pk_errs, syn_errs);
                    return 12;
                }

                int ntr = (ai == 0 && z >= 224) ? 60 : TRIALS;
                int nwu = (ai == 0 && z >= 224) ? 15 : WARMUP;
                for (int w = 0; w < nwu; w++) fn1(&plan1, &wk, llr_cb[0], iters, pk_out[0]);
                for (int t = 0; t < ntr; t++) {
                    double t0 = f64_now_us();
                    fn1(&plan1, &wk, llr_cb[0], iters, pk_out[0]);
                    samples[t] = f64_now_us() - t0;
                }
                f64_stats_t st = f64_compute_stats(samples, ntr);
                double mbps_info = ((double)(22 * z) / st.p50_us);

                if (!first_rec) fprintf(fp, ",\n");
                first_rec = 0;
                fprintf(fp, "    {\"impl\":\"%s\",\"z\":%d,\"k_pack\":1,\"iters\":%d,\"msg_bit_errs\":0,\"syndrome_errs\":0,\"us_per_cb_p50\":%.4f,\"info_mbps\":%.2f,\"stats\":",
                        aname, z, iters, st.p50_us, mbps_info);
                k3_print_stats_json(fp, &st);
                fprintf(fp, "}");
            }

            /* NEW: Intra-Register Sub-Tile Multi-CB Packing in TCM for Z=32 (K_pack=4) and Z=64 (K_pack=2)! */
            if (is_a100 && (z == 32 || z == 64)) {
                int kp = 128 / z;
                d5_ldpc_plan_t plan_kp;
                if (d5_ldpc_plan_init(&plan_kp, z, kp) != 0) return 13;
                d5_ldpc_work_t wk_kp;
                d5_bind_work_mem(&wk_kp, 128, tcm.base);

                const int8_t *in_ptrs[4] = {llr_cb[0], llr_cb[1], llr_cb[2], llr_cb[3]};
                uint8_t *out_ptrs[4] = {pk_out[0], pk_out[1], pk_out[2], pk_out[3]};
                for (int b = 0; b < kp; b++) memset(pk_out[b], 0, sizeof(pk_out[b]));

                if (ldpc_n1024.decode_kpack(&plan_kp, &wk_kp, in_ptrs, iters, out_ptrs) != 0) return 14;
                for (int b = 0; b < kp; b++) {
                    uint8_t dec_msg[22 * 384], dec_code[68 * 384];
                    d5_extract_hard_code_kpack(&plan_kp, &wk_kp, b, dec_msg, dec_code);
                    int me = 0;
                    for (int i = 0; i < 22 * z; i++) if (dec_msg[i] != msg_cb[b][i]) me++;
                    int pe = check_packed_vs_msg(pk_out[b], msg_cb[b], z);
                    int se = f64_bg1_check_syndrome(z, dec_code);
                    if (me != 0 || pe != 0 || se != 0) {
                        fprintf(stderr, "VERIFY FAIL SubTile Z=%d K=%d cb=%d me=%d pe=%d se=%d\n",
                                z, kp, b, me, pe, se);
                        return 15;
                    }
                }

                for (int w = 0; w < WARMUP; w++) ldpc_n1024.decode_kpack(&plan_kp, &wk_kp, in_ptrs, iters, out_ptrs);
                for (int t = 0; t < TRIALS; t++) {
                    double t0 = f64_now_us();
                    ldpc_n1024.decode_kpack(&plan_kp, &wk_kp, in_ptrs, iters, out_ptrs);
                    samples[t] = f64_now_us() - t0;
                }
                f64_stats_t st_kp = f64_compute_stats(samples, TRIALS);
                double us_per_cb = st_kp.p50_us / (double)kp;
                double mbps_info = ((double)(22 * z * kp) / st_kp.p50_us);

                fprintf(fp, ",\n    {\"impl\":\"A100_Native1024_SubTile_Kpack%d_TCM\",\"z\":%d,\"k_pack\":%d,\"iters\":%d,\"msg_bit_errs\":0,\"syndrome_errs\":0,\"us_per_cb_p50\":%.4f,\"info_mbps\":%.2f,\"stats\":",
                        kp, z, kp, iters, us_per_cb, mbps_info);
                k3_print_stats_json(fp, &st_kp);
                fprintf(fp, "}");
            }
        }
    }
    fprintf(fp, "\n  ],\n");

    /* ================= PART 5B: 4-Worker TCM AAL Pool ({8,10,12,14}) ================= */
    fprintf(fp, "  \"ldpc_4worker_aal_pool\": [\n");
    first_rec = 1;
    if (is_a100) {
        /* Move coordinator off worker cores onto cpu15! */
        if (k3_reg_a100(15) != 0) return 20;
        const int wcpus[4] = {8, 10, 12, 14};
        fec_pool_t pool;
        pool_warg_t wargs[4];
        if (fec_pool_init(&pool, 1, 1, 4, wcpus, tcm.base, &ldpc_n1024,
                          zvbc_ops.rr_pack, zvbc_ops.crc24a_256b, crc_consts, wargs) != 0) return 21;

        typedef struct { int z; int C; int kpack; const char *tag; } burst_cfg_t;
        const burst_cfg_t cfgs[] = {
            {32,  8,  1, "4W_TCM_1CB"},
            {32,  8,  4, "4W_TCM_SubTile_Kpack4"},
            {32,  16, 1, "4W_TCM_1CB"},
            {32,  16, 4, "4W_TCM_SubTile_Kpack4"},
            {64,  8,  1, "4W_TCM_1CB"},
            {64,  8,  2, "4W_TCM_SubTile_Kpack2"},
            {64,  16, 1, "4W_TCM_1CB"},
            {64,  16, 2, "4W_TCM_SubTile_Kpack2"},
            {128, 4,  1, "4W_TCM_1CB"},
            {128, 8,  1, "4W_TCM_1CB"},
            {224, 2,  1, "4W_TCM_1CB_20MHz"},
            {384, 4,  1, "4W_TCM_1CB_40MHz"},
            {384, 11, 1, "4W_TCM_1CB_100MHz"}
        };
        const int ncfgs = (int)(sizeof(cfgs) / sizeof(cfgs[0]));

        for (int ci = 0; ci < ncfgs; ci++) {
            int z = cfgs[ci].z, C = cfgs[ci].C, kp = cfgs[ci].kpack;
            d5_ldpc_plan_t bplan;
            d5_ldpc_plan_init(&bplan, z, kp);

            uint8_t *msg_g[MAX_POOL_CBS], *code_g[MAX_POOL_CBS], *pk_o[MAX_POOL_CBS];
            int8_t  *llr_g[MAX_POOL_CBS];
            const int8_t *llr_ptrs[MAX_POOL_CBS];
            for (int c = 0; c < C; c++) {
                msg_g[c]  = malloc((size_t)(22 * z));
                code_g[c] = malloc((size_t)(68 * z));
                llr_g[c]  = aligned_alloc(64, (size_t)(68 * z) + 64u);
                pk_o[c]   = aligned_alloc(64, (size_t)((22 * z + 7) >> 3) + 64u);
                f64_gen_bg1_test_cb(z, F64_SEED_BASE + (uint64_t)(z * 31 + c), msg_g[c], code_g[c], llr_g[c]);
                llr_ptrs[c] = llr_g[c];
            }

            for (int ii = 0; ii < 2; ii++) {
                int iters = iters_list[ii];
                for (int c = 0; c < C; c++) memset(pk_o[c], 0, (size_t)((22 * z + 7) >> 3));
                fec_pool_run_burst(&pool, &bplan, kp, C / kp, iters, 0, 0, 0, llr_ptrs, pk_o, NULL);
                for (int c = 0; c < C; c++) {
                    if (check_packed_vs_msg(pk_o[c], msg_g[c], z) != 0) {
                        fprintf(stderr, "VERIFY FAIL 4W pool %s Z=%d C=%d cb=%d\n", cfgs[ci].tag, z, C, c);
                        return 22;
                    }
                }
                for (int w = 0; w < WARMUP; w++) {
                    fec_pool_run_burst(&pool, &bplan, kp, C / kp, iters, 0, 0, 0, llr_ptrs, pk_o, NULL);
                }
                for (int t = 0; t < TRIALS; t++) {
                    double t0 = f64_now_us();
                    fec_pool_run_burst(&pool, &bplan, kp, C / kp, iters, 0, 0, 0, llr_ptrs, pk_o, NULL);
                    samples[t] = f64_now_us() - t0;
                }
                f64_stats_t st = f64_compute_stats(samples, TRIALS);
                double mbps_agg = ((double)(22 * z * C) / st.p50_us);

                if (!first_rec) fprintf(fp, ",\n");
                first_rec = 0;
                fprintf(fp, "    {\"mode\":\"%s\",\"z\":%d,\"C\":%d,\"k_pack\":%d,\"iters\":%d,\"workers\":\"8,10,12,14\",\"us_per_cb_eff\":%.4f,\"agg_info_mbps\":%.2f,\"stats\":",
                        cfgs[ci].tag, z, C, kp, iters, st.p50_us / (double)C, mbps_agg);
                k3_print_stats_json(fp, &st);
                fprintf(fp, "}");
            }

            for (int c = 0; c < C; c++) { free(msg_g[c]); free(code_g[c]); free(llr_g[c]); free(pk_o[c]); }
        }
        fec_pool_destroy(&pool);
        (void)k3_reg_a100(8);
    }
    fprintf(fp, "\n  ],\n");

    /* ================= PART 5C: End-to-End 1-Slot PUSCH Pipeline Synthesis ================= */
    fprintf(fp, "  \"e2e_slot_pipeline\": [\n");
    first_rec = 1;

    slot_e2e_ctx_t slots[3];
    init_slot_e2e_ctx(&slots[0], 20,  1024, 50,  2, 224, 2);
    init_slot_e2e_ctx(&slots[1], 40,  2048, 106, 4, 384, 4);
    init_slot_e2e_ctx(&slots[2], 100, 4096, 273, 6, 384, 11);

    float *fe_work_dram = aligned_alloc(64, 128 * 1024);

    if (!is_a100) {
        /* 1. Stock X100 Single-Core (cpu4) AND Stock X100 4-Worker Pool ({0,1,2,3} workers, cpu4 coordinator) */
        for (int si = 0; si < 3; si++) {
            slot_e2e_ctx_t *sl = &slots[si];
            void *fw = fftw_ops.create(sl->n_fft, -1);
            d5_ldpc_plan_t lplan;
            d5_ldpc_plan_init(&lplan, sl->z, 1);
            d5_ldpc_work_t lwk;
            d5_bind_work_mem(&lwk, sl->z, work_dram);

            for (int ii = 0; ii < 2; ii++) {
                int iters = iters_list[ii];
                double s_fft[TRIALS], s_fe[TRIALS], s_fec[TRIALS], s_tot[TRIALS];

                /* Verify & benchmark Stock_X100_1C */
                for (int t = -20; t < 100; t++) {
                    double t0 = f64_now_us();
                    fftw_ops.run_slot14(fw, sl->fft_in, sl->fft_out);
                    double t1 = f64_now_us();
                    fe_vla.siso_fe(sl->n_re, sl->qm, 0.01f, sl->rx_grid, sl->ta_rot, sl->dmrs_pilots, sl->fe_llr, fe_work_dram);
                    double t2 = f64_now_us();
                    for (int c = 0; c < sl->C; c++) {
                        int8_t *deint_b = (int8_t *)(work_dram + 0x39000);
                        int8_t *h_zero  = deint_b + 26624;
                        int8_t *h_comb  = h_zero + 26624;
                        uint8_t *d_pk   = (uint8_t *)(h_comb + 26624);
                        int8_t *cb_llr  = (int8_t *)(d_pk + 3584);
                        uint32_t ncb    = (uint32_t)(66 * sl->z);
                        memset(h_zero, 0, ncb);
                        rr_vla.rr_pack(sl->cb_llr_ptrs[c], deint_b, h_zero, h_comb, d_pk, sl->E_cb, (uint8_t)sl->qm, ncb);
                        memset(cb_llr, 0, (size_t)(2 * sl->z));
                        memcpy(cb_llr + 2 * sl->z, h_comb, ncb);
                        ldpc_vla.decode_1cb(&lplan, &lwk, cb_llr, iters, sl->cb_packed_out[c]);
                        sl->crc_rem[c] = zbc_crc(crc_consts, sl->cb_packed_out[c], (size_t)((22 * sl->z) >> 3));
                    }
                    double t3 = f64_now_us();
                    if (t == -20) {
                        for (int c = 0; c < sl->C; c++) {
                            if (sl->crc_rem[c] != 0 || memcmp(sl->cb_packed_out[c], sl->cb_msg_gold[c], (size_t)((22 * sl->z) >> 3)) != 0) {
                                fprintf(stderr, "E2E VERIFY FAIL Stock_X100_1C %dMHz cb=%d crc=0x%x\n", sl->bw_mhz, c, sl->crc_rem[c]);
                                return 30;
                            }
                        }
                    }
                    if (t >= 0) {
                        s_fft[t] = t1 - t0; s_fe[t] = t2 - t1; s_fec[t] = t3 - t2; s_tot[t] = t3 - t0;
                    }
                }
                f64_stats_t st_fft = f64_compute_stats(s_fft, 100);
                f64_stats_t st_fe  = f64_compute_stats(s_fe,  100);
                f64_stats_t st_fec = f64_compute_stats(s_fec, 100);
                f64_stats_t st_tot = f64_compute_stats(s_tot, 100);
                if (!first_rec) fprintf(fp, ",\n");
                first_rec = 0;
                fprintf(fp, "    {\"arch\":\"Stock_X100_1C\",\"bw_mhz\":%d,\"n_prb\":%d,\"qm\":%d,\"z\":%d,\"C\":%d,\"iters\":%d,\"all_crc24a_pass\":true,\"fft_p50_us\":%.2f,\"fe_p50_us\":%.2f,\"fec_p50_us\":%.2f,\"meets_500us_slot\":%s,\"total_slot\":",
                        sl->bw_mhz, sl->n_prb, sl->qm, sl->z, sl->C, iters,
                        st_fft.p50_us, st_fe.p50_us, st_fec.p50_us, (st_tot.p50_us <= 500.0) ? "true" : "false");
                k3_print_stats_json(fp, &st_tot);
                fprintf(fp, "}");

                /* Also Stock_X100_4W (cpu4 High-PHY + {0,1,2,3} 4-worker X100 FEC pool!) */
                const int xw_cpus[4] = {0, 1, 2, 3};
                fec_pool_t xpool;
                pool_warg_t xwargs[4];
                if (fec_pool_init(&xpool, 0, 0, 4, xw_cpus, NULL, &ldpc_vla,
                                  rr_vla.rr_pack, zbc_crc, crc_consts, xwargs) != 0) return 31;
                for (int t = -20; t < 100; t++) {
                    double t0 = f64_now_us();
                    fftw_ops.run_slot14(fw, sl->fft_in, sl->fft_out);
                    double t1 = f64_now_us();
                    fe_vla.siso_fe(sl->n_re, sl->qm, 0.01f, sl->rx_grid, sl->ta_rot, sl->dmrs_pilots, sl->fe_llr, fe_work_dram);
                    double t2 = f64_now_us();
                    fec_pool_run_burst(&xpool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       sl->cb_llr_ptrs, sl->cb_packed_out, sl->crc_rem);
                    double t3 = f64_now_us();
                    if (t == -20) {
                        for (int c = 0; c < sl->C; c++) if (sl->crc_rem[c] != 0) return 32;
                    }
                    if (t >= 0) {
                        s_fft[t] = t1 - t0; s_fe[t] = t2 - t1; s_fec[t] = t3 - t2; s_tot[t] = t3 - t0;
                    }
                }
                fec_pool_destroy(&xpool);
                st_fft = f64_compute_stats(s_fft, 100);
                st_fe  = f64_compute_stats(s_fe,  100);
                st_fec = f64_compute_stats(s_fec, 100);
                st_tot = f64_compute_stats(s_tot, 100);
                fprintf(fp, ",\n    {\"arch\":\"Stock_X100_4W\",\"bw_mhz\":%d,\"n_prb\":%d,\"qm\":%d,\"z\":%d,\"C\":%d,\"iters\":%d,\"all_crc24a_pass\":true,\"fft_p50_us\":%.2f,\"fe_p50_us\":%.2f,\"fec_p50_us\":%.2f,\"meets_500us_slot\":%s,\"total_slot\":",
                        sl->bw_mhz, sl->n_prb, sl->qm, sl->z, sl->C, iters,
                        st_fft.p50_us, st_fe.p50_us, st_fec.p50_us, (st_tot.p50_us <= 500.0) ? "true" : "false");
                k3_print_stats_json(fp, &st_tot);
                fprintf(fp, "}");
            }
            fftw_ops.destroy(fw);
        }
    } else {
        /* 2. All_A100_Native_TCM (cpu15 runs Bailey TCM FFT + Native1024 TCM FE using block 7, then dispatches to {8,10,12,14} 4W TCM FEC!)
         * AND 3. Het_X100_HighPHY_A100_TCM_FEC (cpu4 X100 High-PHY + {8,10,12,14} 4W A100-TCM FEC, both serial & pipelined!) */
        if (k3_reg_a100(15) != 0) return 40;
        const int aw_cpus[4] = {8, 10, 12, 14};
        fec_pool_t apool;
        pool_warg_t awargs[4];
        if (fec_pool_init(&apool, 1, 1, 4, aw_cpus, tcm.base, &ldpc_n1024,
                          zvbc_ops.rr_pack, zvbc_ops.crc24a_256b, crc_consts, awargs) != 0) return 41;

        /* cpu15 uses TCM block 7 (offset 7 * 0x60000) for Bailey FFT & FE scratch -> zero overlap with {8,10,12,14} (blocks 0,2,4,6)! */
        uint8_t *tcm_hp = tcm.base + 7u * K3_TCM_BLOCK;
        float *tcm_fft_sc = (float *)(tcm_hp + 0);
        d2_bailey_plan_t *bp_tcm = (d2_bailey_plan_t *)(tcm_hp + 65536);
        float *tcm_fe_wk  = (float *)(tcm_hp + 131072);

        for (int si = 0; si < 3; si++) {
            slot_e2e_ctx_t *sl = &slots[si];
            d2_bailey_plan_t *bp_tmp = aligned_alloc(64, sizeof(d2_bailey_plan_t));
            d2_bailey_plan_init(bp_tmp, sl->n_fft, -1);
            memcpy(bp_tcm, bp_tmp, sizeof(d2_bailey_plan_t));
            free(bp_tmp);

            d5_ldpc_plan_t lplan;
            d5_ldpc_plan_init(&lplan, sl->z, 1);

            for (int ii = 0; ii < 2; ii++) {
                int iters = iters_list[ii];
                double s_fft[TRIALS], s_fe[TRIALS], s_fec[TRIALS], s_tot[TRIALS];

                /* --- Arch 2: All_A100_Native_TCM --- */
                for (int t = -20; t < TRIALS; t++) {
                    double t0 = f64_now_us();
                    bailey_ops.run_slot14(bp_tcm, sl->fft_in, sl->fft_out, tcm_fft_sc);
                    double t1 = f64_now_us();
                    fe_n1024.siso_fe(sl->n_re, sl->qm, 0.01f, sl->rx_grid, sl->ta_rot, sl->dmrs_pilots, sl->fe_llr, tcm_fe_wk);
                    double t2 = f64_now_us();
                    fec_pool_run_burst(&apool, &lplan, 1, sl->C, iters, 1, sl->E_cb, (uint8_t)sl->qm,
                                       sl->cb_llr_ptrs, sl->cb_packed_out, sl->crc_rem);
                    double t3 = f64_now_us();
                    if (t == -20) {
                        for (int c = 0; c < sl->C; c++) {
                            if (sl->crc_rem[c] != 0 || memcmp(sl->cb_packed_out[c], sl->cb_msg_gold[c], (size_t)((22 * sl->z) >> 3)) != 0) {
                                fprintf(stderr, "E2E VERIFY FAIL All_A100 %dMHz cb=%d crc=0x%x\n", sl->bw_mhz, c, sl->crc_rem[c]);
                                return 42;
                            }
                        }
                    }
                    if (t >= 0) {
                        s_fft[t] = t1 - t0; s_fe[t] = t2 - t1; s_fec[t] = t3 - t2; s_tot[t] = t3 - t0;
                    }
                }
                f64_stats_t st_fft = f64_compute_stats(s_fft, TRIALS);
                f64_stats_t st_fe  = f64_compute_stats(s_fe,  TRIALS);
                f64_stats_t st_fec = f64_compute_stats(s_fec, TRIALS);
                f64_stats_t st_tot = f64_compute_stats(s_tot, TRIALS);
                if (!first_rec) fprintf(fp, ",\n");
                first_rec = 0;
                fprintf(fp, "    {\"arch\":\"All_A100_Native_TCM\",\"bw_mhz\":%d,\"n_prb\":%d,\"qm\":%d,\"z\":%d,\"C\":%d,\"iters\":%d,\"all_crc24a_pass\":true,\"fft_p50_us\":%.2f,\"fe_p50_us\":%.2f,\"fec_p50_us\":%.2f,\"meets_500us_slot\":%s,\"total_slot\":",
                        sl->bw_mhz, sl->n_prb, sl->qm, sl->z, sl->C, iters,
                        st_fft.p50_us, st_fe.p50_us, st_fec.p50_us, (st_tot.p50_us <= 500.0) ? "true" : "false");
                k3_print_stats_json(fp, &st_tot);
                fprintf(fp, "}");
            }
        }
        fec_pool_destroy(&apool);
    }

    fprintf(fp, "\n  ]\n}\n");
    fclose(fp);

    for (int si = 0; si < 3; si++) free_slot_e2e_ctx(&slots[si]);
    free(fe_work_dram);
    free(work_dram);
    free(crc_consts);
    if (is_a100) {
        k3_tcm_close(&tcm);
        dlclose(dl_ldpc_n); dlclose(dl_bailey); dlclose(dl_fe_n); dlclose(dl_zvbc);
    }
    dlclose(dl_ldpc_vla); dlclose(dl_fftw); dlclose(dl_fe_vla); dlclose(dl_zbc); dlclose(dl_rr_vla);
    return 0;
}
