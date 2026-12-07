/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef T5Q_DEC_H
#define T5Q_DEC_H
#include "t5q_graph.h"

#include <stdint.h>

typedef struct t5q_work {
  int16_t *L;
  int8_t *R;
  int8_t *q;
  int z;
  int lstride;
  int rstride;
  int qstride;
} t5q_work;

typedef struct t5q_state {
  int16_t *L;
  int8_t *R;
  int z;
  int nedges;
} t5q_state;

int t5q_work_init(t5q_work *w, const t5q_graph *g);
void t5q_work_poison(t5q_work *w);
int t5q_work_sentinels(const t5q_work *w);
void t5q_work_free(t5q_work *w);

void t5q_cn_ref(const int16_t *l_old, const int8_t *r_old, int deg, int16_t *l_new,
                int8_t *r_new);

int t5q_scalar_open(t5q_state *st, const t5q_graph *g);
void t5q_scalar_close(t5q_state *st);
int t5q_scalar_load(t5q_state *st, const t5q_graph *g, const int16_t *llr);
int t5q_scalar_iter(t5q_state *st, const t5q_graph *g);
int t5q_scalar_export(const t5q_state *st, const t5q_graph *g, int16_t *out_l, int8_t *out_r);
int t5q_scalar_decode(const t5q_graph *g, const int16_t *llr, int iters, int16_t *out_l,
                      int8_t *out_r);

int t5q_vla_prepare(const t5q_graph *g, t5q_work *w, const int16_t *llr);
int t5q_vla_kernel(const t5q_graph *g, t5q_work *w, int iters);
int t5q_vla_export(const t5q_graph *g, const t5q_work *w, int16_t *out_l, int8_t *out_r);
int t5q_vla_decode(const t5q_graph *g, t5q_work *w, const int16_t *llr, int iters,
                   int16_t *out_l, int8_t *out_r);
int t5q_native_prepare(const t5q_graph *g, t5q_work *w, const int16_t *llr);
int t5q_native_kernel(const t5q_graph *g, t5q_work *w, int iters);
int t5q_native_export(const t5q_graph *g, const t5q_work *w, int16_t *out_l, int8_t *out_r);
int t5q_native_decode(const t5q_graph *g, t5q_work *w, const int16_t *llr, int iters,
                      int16_t *out_l, int8_t *out_r);

/* 0 match, 1 not applicable (z!=384), negative on error. T5c ABI is unchanged. */
int t5q_bridge_decode(const t5q_graph *g, const int16_t *llr, int iters, int16_t *out_l,
                      int8_t *out_r);

/* Grouped decode. early_stop is the separate ET contract, scalar and native only. */
int t5q_cmd_decode(int argc, char **argv, int early_stop);

#endif
