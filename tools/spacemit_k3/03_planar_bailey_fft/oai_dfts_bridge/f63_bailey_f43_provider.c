/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __riscv_v_fixed_vlen
#error "f63_bailey_f43_provider.c requires -mrvv-vector-bits=zvl"
#endif
_Static_assert(__riscv_v_fixed_vlen == 1024, "VLEN must be 1024");

#include "f43_plan.h"
#include "f63_fft_v1024.h"
#include <pthread.h>

static f63_fft_v1024_plan g_b1024_fwd;
static f63_fft_v1024_plan g_b1024_inv;
static f63_fft_v1024_plan g_b2048_fwd;
static f63_fft_v1024_plan g_b2048_inv;
static pthread_once_t g_b_once = PTHREAD_ONCE_INIT;
static int g_b_ok = 0;

static void init_bailey_plans(void) {
  if (f63_fft_v1024_plan_init(&g_b1024_fwd, 1024, -1) == 0 &&
      f63_fft_v1024_plan_init(&g_b1024_inv, 1024,  1) == 0 &&
      f63_fft_v1024_plan_init(&g_b2048_fwd, 2048, -1) == 0 &&
      f63_fft_v1024_plan_init(&g_b2048_inv, 2048,  1) == 0) {
    g_b_ok = 1;
  }
}

int f43_dft(const f43_plan *plan, const int16_t *in, int16_t *out, t2c_info *info) {
  const f63_fft_v1024_plan *bp = NULL;
  if (!plan || !in || !out || plan->ready != 1 || plan->magic != (uint32_t)F43_MAGIC)
    return T2C_ERR_NULL;
  pthread_once(&g_b_once, init_bailey_plans);
  if (!g_b_ok)
    return T2C_ERR_N;
  if (plan->n == 1024)
    bp = (plan->sign == -1) ? &g_b1024_fwd : &g_b1024_inv;
  else if (plan->n == 2048)
    bp = (plan->sign == -1) ? &g_b2048_fwd : &g_b2048_inv;
  else
    return T2C_ERR_N;
  if (info) {
    info->sat_events = 0;
    info->twiddle_clips = 0;
  }
  return f63_fft_v1024_run(bp, in, out) == 0 ? 0 : T2C_ERR_VLEN;
}
