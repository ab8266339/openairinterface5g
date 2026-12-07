/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Included inside nrLDPC_coding_segment_decoder_f63.c (-march=rv64gc -fno-tree-vectorize) */
#include "f63_ldpc_v1024_fast.h"
#include "t6z_layout.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

extern int check_crc(uint8_t *decoded_bytes, uint32_t n, uint8_t crc_type);

typedef int (*f63_deinterleave_rm_fn)(const int16_t *llr_f, int16_t *harq_e, int16_t *harq_d,
                                      uint32_t E, uint8_t Qm, uint32_t N, uint32_t Ncb,
                                      uint32_t k0, uint8_t clear, uint32_t F, uint32_t Foffset);

typedef int (*f63_decode_oai_cb_fn)(const f63_ldpc_fast_plan *fp, t5q_work *w,
                                    const int16_t *harq_d, int z, int kprime, int k, int kc,
                                    int max_iters, int early_stop,
                                    uint8_t *out_c, size_t out_cap, uint8_t crc_type,
                                    f63_oai_crc_fn crc_fn, int *crc_ok_out, int *iters_used_out);

enum { F63_MAX_FEC_WORKERS = 4 };

typedef struct f63_fec_worker {
  int idx;
  int cpu;
  t5q_work work[4]; /* indexed by z_idx: 0->224, 1->288, 2->352, 3->384 */
  void *dram_mem;
} f63_fec_worker;

static struct {
  pthread_once_t once;
  int enabled;
  int use_tcm;
  int use_spin;
  int early_stop;
  int max_iters;
  int nworkers;
  int cpus[F63_MAX_FEC_WORKERS];
  int lock_fd;
  int tcm_fd;
  unsigned char *tcm_map;
  void *dl;
  f63_deinterleave_rm_fn deint_rm_cb;
  f63_decode_oai_cb_fn decode_cb;
  t5q_graphs graphs;
  f63_ldpc_fast_plan plans[4]; /* 224, 288, 352, 384 */
  pthread_t threads[F63_MAX_FEC_WORKERS];
  f63_fec_worker wctx[F63_MAX_FEC_WORKERS];

  pthread_mutex_t mu;
  pthread_cond_t cv_work;
  pthread_cond_t cv_done;
  nrLDPC_decoding_parameters_t *cur_arr;
  int cur_n;
  _Atomic int next_idx;
  _Atomic int done_cnt;
  _Atomic int spin_gen;
  _Atomic int ready_cnt;
  _Atomic int stop;

  _Atomic uint64_t stat_slots;
  _Atomic uint64_t stat_cbs;
  _Atomic uint64_t stat_iters;
  _Atomic uint64_t stat_crc_ok;
} g_f63_fec = { .once = PTHREAD_ONCE_INIT, .lock_fd = -1, .tcm_fd = -1 };

static int f63_z_to_idx(int z) {
  if (z == 224) return 0;
  if (z == 288) return 1;
  if (z == 352) return 2;
  if (z == 384) return 3;
  return -1;
}

static size_t f63_rd_vlenb(void) {
  size_t v;
  __asm__ volatile("csrr %0, 0xc22" : "=r"(v));
  return v;
}

static int f63_reg_a100(int cpu) {
  char buf[32];
  long tid = (long)syscall(SYS_gettid);
  int fd = open("/proc/set_ai_thread", O_WRONLY);
  if (fd < 0) return -1;
  int n = snprintf(buf, sizeof(buf), "%ld", tid);
  int ok = (write(fd, buf, (size_t)n) == n);
  close(fd);
  if (!ok) return -2;
  unsigned char mask[128];
  memset(mask, 0, sizeof(mask));
  mask[cpu / 8] |= (unsigned char)(1u << (cpu % 8));
  if (syscall(SYS_sched_setaffinity, 0, (long)sizeof(mask), (long)(uintptr_t)mask) < 0)
    return -3;
  unsigned int obs_cpu = 999, obs_node = 0;
  if (syscall(SYS_getcpu, (long)(uintptr_t)&obs_cpu, (long)(uintptr_t)&obs_node, 0) < 0)
    return -4;
  if ((int)obs_cpu != cpu || f63_rd_vlenb() != 128u) return -5;
  return 0;
}

static void f63_process_one_cb_on_worker(f63_fec_worker *wk, nrLDPC_decoding_parameters_t *rdata) {
  t_nrLDPC_dec_params *p_dec = &rdata->decoderParms;
  const int K = (int)rdata->K;
  const int Kprime_in = K - (int)rdata->F;
  const int A = (int)rdata->A;
  const int E = rdata->E;
  const int Qm = rdata->Qm;
  const int rv_index = rdata->rv_index;
  const int Kc = rdata->Kc;
  const int Z = (int)rdata->Z;
  short *ulsch_llr = rdata->llr;
  int16_t harq_e[E] __attribute__((aligned(64)));
  const uint32_t foffset = (uint32_t)(K - (int)rdata->F - 2 * p_dec->Z);
  int rm_rc = -1;
  if (g_f63_fec.deint_rm_cb && p_dec->BG == 1) {
    const nr_ldpc_geometry_t geo = nr_ldpc_soft_buffer_geometry(
        rdata->tbslbrm, p_dec->BG, p_dec->Z, rdata->C, (uint8_t)rv_index);
    rm_rc = g_f63_fec.deint_rm_cb(ulsch_llr, harq_e, rdata->d, (uint32_t)E, (uint8_t)Qm,
                                  geo.N, geo.Ncb, geo.k0, rdata->d_to_be_cleared,
                                  (uint32_t)rdata->F, foffset);
  } else {
    nr_deinterleaving_ldpc(E, Qm, harq_e, ulsch_llr);
    rm_rc = nr_rate_matching_ldpc_rx(rdata->tbslbrm, p_dec->BG, p_dec->Z, rdata->d, harq_e,
                                     rdata->C, rv_index, rdata->d_to_be_cleared, E, rdata->F,
                                     foffset);
  }
  if (rm_rc != 0) {
    memset(rdata->c, 0, (size_t)(K >> 3));
    *rdata->decodeSuccess = false;
    set_abort(rdata->abort_decode, true);
    return;
  }
  p_dec->crc_type = crcType(rdata->C, A);
  p_dec->Kprime = lenWithCrc(rdata->C, A);
  (void)Kprime_in;

  start_meas(&rdata->ts_ldpc_decode);
  int zidx = f63_z_to_idx(Z);
  int crc_ok = 0, iters_used = g_f63_fec.max_iters;
  int rc = -1;
  if (zidx >= 0 && p_dec->BG == 1 && Kc == 68) {
    rc = g_f63_fec.decode_cb(&g_f63_fec.plans[zidx], &wk->work[zidx],
                             rdata->d, Z, (int)p_dec->Kprime, K, Kc,
                             g_f63_fec.max_iters, g_f63_fec.early_stop,
                             rdata->c, (size_t)(K >> 3), p_dec->crc_type,
                             p_dec->check_crc ? p_dec->check_crc : check_crc,
                             &crc_ok, &iters_used);
  }
  if (rc == 0 && crc_ok) {
    *rdata->decodeSuccess = true;
    atomic_fetch_add_explicit(&g_f63_fec.stat_crc_ok, 1, memory_order_relaxed);
  } else {
    memset(rdata->c, 0, (size_t)(K >> 3));
    *rdata->decodeSuccess = false;
    set_abort(rdata->abort_decode, true);
  }
  atomic_fetch_add_explicit(&g_f63_fec.stat_cbs, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&g_f63_fec.stat_iters, (uint64_t)iters_used, memory_order_relaxed);
  stop_meas(&rdata->ts_ldpc_decode);
}

static void *f63_fec_worker_main(void *arg) {
  f63_fec_worker *wk = (f63_fec_worker *)arg;
  if (f63_reg_a100(wk->cpu) != 0) {
    fprintf(stderr, "F63_AAL_FEC: worker %d failed A100 bind cpu=%d\n", wk->idx, wk->cpu);
    abort();
  }
  unsigned char *blk = g_f63_fec.use_tcm
      ? (g_f63_fec.tcm_map + (size_t)(wk->cpu - 8) * (size_t)T6Z_TCM_BLOCK)
      : (unsigned char *)wk->dram_mem;
  const int zs[4] = {224, 288, 352, 384};
  for (int k = 0; k < 4; k++) {
    int z = zs[k];
    memset(&wk->work[k], 0, sizeof(t5q_work));
    wk->work[k].z = z;
    wk->work[k].lstride = (int)T6Z_LSTRIDE(z);
    wk->work[k].rstride = (int)T6Z_RSTRIDE(z);
    wk->work[k].qstride = (int)T6Z_QSTRIDE(z);
    wk->work[k].L = (int16_t *)(blk + T6Z_OFF_L);
    wk->work[k].R = (int8_t *)(blk + T6Z_OFF_R(z));
    wk->work[k].q = (int8_t *)(blk + T6Z_OFF_Q(z));
  }
  atomic_fetch_add_explicit(&g_f63_fec.ready_cnt, 1, memory_order_release);

  int my_gen = 0;
  for (;;) {
    if (g_f63_fec.use_spin) {
      int g;
      for (;;) {
        if (atomic_load_explicit(&g_f63_fec.stop, memory_order_acquire))
          return NULL;
        g = atomic_load_explicit(&g_f63_fec.spin_gen, memory_order_acquire);
        if (g != my_gen) break;
        __asm__ volatile("" ::: "memory");
      }
      my_gen = g;
      for (;;) {
        int j = atomic_fetch_add_explicit(&g_f63_fec.next_idx, 1, memory_order_acq_rel);
        if (j >= g_f63_fec.cur_n) break;
        f63_process_one_cb_on_worker(wk, &g_f63_fec.cur_arr[j]);
        atomic_fetch_add_explicit(&g_f63_fec.done_cnt, 1, memory_order_release);
      }
    } else {
      pthread_mutex_lock(&g_f63_fec.mu);
      while (!atomic_load_explicit(&g_f63_fec.stop, memory_order_relaxed) &&
             g_f63_fec.spin_gen == my_gen)
        pthread_cond_wait(&g_f63_fec.cv_work, &g_f63_fec.mu);
      if (atomic_load_explicit(&g_f63_fec.stop, memory_order_relaxed)) {
        pthread_mutex_unlock(&g_f63_fec.mu);
        return NULL;
      }
      my_gen = g_f63_fec.spin_gen;
      pthread_mutex_unlock(&g_f63_fec.mu);
      for (;;) {
        int j = atomic_fetch_add_explicit(&g_f63_fec.next_idx, 1, memory_order_acq_rel);
        if (j >= g_f63_fec.cur_n) break;
        f63_process_one_cb_on_worker(wk, &g_f63_fec.cur_arr[j]);
        int d = atomic_fetch_add_explicit(&g_f63_fec.done_cnt, 1, memory_order_acq_rel) + 1;
        if (d == g_f63_fec.cur_n) {
          pthread_mutex_lock(&g_f63_fec.mu);
          pthread_cond_signal(&g_f63_fec.cv_done);
          pthread_mutex_unlock(&g_f63_fec.mu);
        }
      }
    }
  }
}

static void f63_fec_init_once(void) {
  const char *en = getenv("F63_AAL_FEC");
  if (!en || strcmp(en, "1") != 0)
    return;
  const char *so = getenv("F63_FEC_SO");
  const char *csv = getenv("F63_FEC_CSV");
  const char *leg = getenv("F63_FEC_LEGACY");
  if (!csv) csv = "/opt/oai/k3_port/service_integration_candidate_f47_q1_01/data/5G_bg1.csv";
  if (!leg) leg = "/opt/oai/k3_port/service_integration_candidate_f47_q1_01/data/bg1_z384.h";
  if (!so) {
    fprintf(stderr, "F63_AAL_FEC: F63_FEC_SO missing\n");
    return;
  }

  g_f63_fec.use_tcm = getenv("F63_FEC_TCM") ? atoi(getenv("F63_FEC_TCM")) : 1;
  g_f63_fec.use_spin = getenv("F63_FEC_SPIN") ? atoi(getenv("F63_FEC_SPIN")) : 1;
  g_f63_fec.early_stop = getenv("F63_FEC_EARLY_STOP") ? atoi(getenv("F63_FEC_EARLY_STOP")) : 1;
  g_f63_fec.max_iters = getenv("F63_FEC_MAX_ITERS") ? atoi(getenv("F63_FEC_MAX_ITERS")) : 8;

  int def_cpus[4] = {8, 10, 13, 14};
  int nw = 0;
  const char *cs = getenv("F63_FEC_CPUS");
  if (cs && *cs) {
    char *tmp = strdup(cs);
    char *tok = strtok(tmp, ",");
    while (tok && nw < F63_MAX_FEC_WORKERS) {
      g_f63_fec.cpus[nw++] = atoi(tok);
      tok = strtok(NULL, ",");
    }
    free(tmp);
  } else {
    nw = 2;
    g_f63_fec.cpus[0] = def_cpus[0];
    g_f63_fec.cpus[1] = def_cpus[1];
  }
  g_f63_fec.nworkers = nw;

  char err[256] = {0};
  if (t5q_graph_load(csv, leg, &g_f63_fec.graphs, err, sizeof(err)) != 0) {
    fprintf(stderr, "F63_AAL_FEC graph load failed: %s\n", err);
    return;
  }
  const int zs[4] = {224, 288, 352, 384};
  for (int k = 0; k < 4; k++) {
    int z = zs[k];
    if (f63_ldpc_fast_plan_init(&g_f63_fec.plans[k], t5q_graph_by_z(&g_f63_fec.graphs, z),
                                (int)T6Z_LSTRIDE(z), (int)T6Z_RSTRIDE(z)) != 0) {
      fprintf(stderr, "F63_AAL_FEC plan init failed z=%d\n", z);
      return;
    }
  }

  g_f63_fec.dl = dlopen(so, RTLD_NOW | RTLD_LOCAL);
  if (!g_f63_fec.dl ||
      !(*(void **)&g_f63_fec.decode_cb = dlsym(g_f63_fec.dl, "f63_ldpc_v1024_decode_oai_cb"))) {
    fprintf(stderr, "F63_AAL_FEC dlopen/dlsym failed: %s\n", dlerror());
    return;
  }
  if (!getenv("F63_SCALAR_RM") || strcmp(getenv("F63_SCALAR_RM"), "1") != 0) {
    *(void **)&g_f63_fec.deint_rm_cb = dlsym(g_f63_fec.dl, "f63_ldpc_v1024_deinterleave_rm");
  }

  if (g_f63_fec.use_tcm) {
    g_f63_fec.lock_fd = open("/opt/oai/k3_port/T6p_private_workers/tcm_reservation.lock", O_CREAT | O_RDWR, 0666);
    if (g_f63_fec.lock_fd < 0 || flock(g_f63_fec.lock_fd, LOCK_EX) != 0) {
      fprintf(stderr, "F63_AAL_FEC tcm lock failed\n");
      return;
    }
    g_f63_fec.tcm_fd = open("/dev/tcm", O_RDWR | O_SYNC);
    if (g_f63_fec.tcm_fd < 0) {
      fprintf(stderr, "F63_AAL_FEC /dev/tcm open failed\n");
      return;
    }
    g_f63_fec.tcm_map = mmap(NULL, (size_t)T6Z_TCM_MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, g_f63_fec.tcm_fd, 0);
    if (g_f63_fec.tcm_map == MAP_FAILED) {
      fprintf(stderr, "F63_AAL_FEC /dev/tcm mmap failed\n");
      return;
    }
  }

  pthread_mutex_init(&g_f63_fec.mu, NULL);
  pthread_cond_init(&g_f63_fec.cv_work, NULL);
  pthread_cond_init(&g_f63_fec.cv_done, NULL);

  for (int i = 0; i < nw; i++) {
    g_f63_fec.wctx[i].idx = i;
    g_f63_fec.wctx[i].cpu = g_f63_fec.cpus[i];
    if (!g_f63_fec.use_tcm) {
      if (posix_memalign(&g_f63_fec.wctx[i].dram_mem, 128, (size_t)T6Z_TCM_BLOCK) != 0)
        abort();
    }
    pthread_create(&g_f63_fec.threads[i], NULL, f63_fec_worker_main, &g_f63_fec.wctx[i]);
  }
  while (atomic_load_explicit(&g_f63_fec.ready_cnt, memory_order_acquire) < nw)
    __asm__ volatile("" ::: "memory");

  g_f63_fec.enabled = 1;
  fprintf(stderr, "F63_AAL_FEC_READY workers=%d tcm=%d spin=%d early_stop=%d max_iters=%d\n",
          nw, g_f63_fec.use_tcm, g_f63_fec.use_spin, g_f63_fec.early_stop, g_f63_fec.max_iters);
}

static int f63_aal_fec_active(nrLDPC_slot_decoding_parameters_t *slot_p) {
  pthread_once(&g_f63_fec.once, f63_fec_init_once);
  if (!g_f63_fec.enabled || !slot_p || slot_p->nb_TBs <= 0)
    return 0;
  for (int i = 0; i < slot_p->nb_TBs; i++) {
    if (slot_p->TBs[i].BG != 1 || f63_z_to_idx(slot_p->TBs[i].Z) < 0)
      return 0;
  }
  return 1;
}

static void f63_aal_fec_run_slot(nrLDPC_decoding_parameters_t *arr, int n) {
  if (n <= 0) return;
  atomic_fetch_add_explicit(&g_f63_fec.stat_slots, 1, memory_order_relaxed);
  g_f63_fec.cur_arr = arr;
  g_f63_fec.cur_n = n;
  atomic_store_explicit(&g_f63_fec.next_idx, 0, memory_order_relaxed);
  atomic_store_explicit(&g_f63_fec.done_cnt, 0, memory_order_relaxed);

  if (g_f63_fec.use_spin) {
    atomic_fetch_add_explicit(&g_f63_fec.spin_gen, 1, memory_order_release);
    while (atomic_load_explicit(&g_f63_fec.done_cnt, memory_order_acquire) < n)
      __asm__ volatile("" ::: "memory");
  } else {
    pthread_mutex_lock(&g_f63_fec.mu);
    g_f63_fec.spin_gen++;
    pthread_cond_broadcast(&g_f63_fec.cv_work);
    while (atomic_load_explicit(&g_f63_fec.done_cnt, memory_order_acquire) < n)
      pthread_cond_wait(&g_f63_fec.cv_done, &g_f63_fec.mu);
    pthread_mutex_unlock(&g_f63_fec.mu);
  }
}

static void __attribute__((destructor)) f63_aal_fec_fini(void) {
  if (!g_f63_fec.enabled) return;
  uint64_t slots = atomic_load_explicit(&g_f63_fec.stat_slots, memory_order_relaxed);
  uint64_t cbs = atomic_load_explicit(&g_f63_fec.stat_cbs, memory_order_relaxed);
  uint64_t iters = atomic_load_explicit(&g_f63_fec.stat_iters, memory_order_relaxed);
  uint64_t ok = atomic_load_explicit(&g_f63_fec.stat_crc_ok, memory_order_relaxed);
  fprintf(stderr, "F63_AAL_FEC_SUMMARY slots=%llu cbs=%llu crc_ok=%llu total_iters=%llu avg_iters=%.3f\n",
          (unsigned long long)slots, (unsigned long long)cbs, (unsigned long long)ok,
          (unsigned long long)iters, cbs ? (double)iters / (double)cbs : 0.0);
  atomic_store_explicit(&g_f63_fec.stop, 1, memory_order_release);
  if (!g_f63_fec.use_spin) {
    pthread_mutex_lock(&g_f63_fec.mu);
    pthread_cond_broadcast(&g_f63_fec.cv_work);
    pthread_mutex_unlock(&g_f63_fec.mu);
  }
  for (int i = 0; i < g_f63_fec.nworkers; i++)
    pthread_join(g_f63_fec.threads[i], NULL);
  if (g_f63_fec.tcm_map && g_f63_fec.tcm_map != MAP_FAILED)
    munmap(g_f63_fec.tcm_map, (size_t)T6Z_TCM_MAP_SIZE);
  if (g_f63_fec.tcm_fd >= 0) close(g_f63_fec.tcm_fd);
  if (g_f63_fec.lock_fd >= 0) { flock(g_f63_fec.lock_fd, LOCK_UN); close(g_f63_fec.lock_fd); }
}
