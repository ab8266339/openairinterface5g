/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "t5q_dec.h"

#include <stdlib.h>
#include <string.h>

int t5q_work_init(t5q_work *w, const t5q_graph *g) {
  size_t lstride;
  size_t rstride;
  size_t qstride;
  if (!w || !g)
    return -1;
  memset(w, 0, sizeof *w);
  w->z = g->z;
  w->lstride = 2 * g->z + T5Q_SENT_I16;
  w->rstride = g->z + T5Q_SENT_I8;
  w->qstride = g->z + T5Q_SENT_I8;
  lstride = (size_t)w->lstride;
  rstride = (size_t)w->rstride;
  qstride = (size_t)w->qstride;
  w->L = (int16_t *)malloc((size_t)T5Q_COL * lstride * sizeof(int16_t));
  w->R = (int8_t *)malloc((size_t)g->nedges * rstride);
  w->q = (int8_t *)malloc((size_t)T5Q_MAX_DEG * qstride);
  if (!w->L || !w->R || !w->q) {
    t5q_work_free(w);
    return -1;
  }
  t5q_work_poison(w);
  return 0;
}

void t5q_work_poison(t5q_work *w) {
  size_t lcount;
  size_t rcount;
  size_t qcount;
  size_t i;
  if (!w || !w->L || !w->R || !w->q)
    return;
  lcount = (size_t)T5Q_COL * (size_t)w->lstride;
  rcount = (size_t)T5Q_EDGES * (size_t)w->rstride;
  qcount = (size_t)T5Q_MAX_DEG * (size_t)w->qstride;
  for (i = 0; i < lcount; i++)
    w->L[i] = (int16_t)0x5A5A;
  for (i = 0; i < rcount; i++)
    w->R[i] = (int8_t)0x5A;
  for (i = 0; i < qcount; i++)
    w->q[i] = (int8_t)0x5A;
}

int t5q_work_sentinels(const t5q_work *w) {
  int col, e, s;
  if (!w || !w->L || !w->R || !w->q)
    return -1;
  for (col = 0; col < T5Q_COL; col++) {
    for (s = 0; s < T5Q_SENT_I16; s++) {
      int16_t v = w->L[(size_t)col * (size_t)w->lstride + (size_t)(2 * w->z + s)];
      if (v != (int16_t)0x5A5A)
        return -1;
    }
  }
  for (e = 0; e < T5Q_EDGES; e++) {
    for (s = 0; s < T5Q_SENT_I8; s++) {
      if (w->R[(size_t)e * (size_t)w->rstride + (size_t)w->z + (size_t)s] != (int8_t)0x5A)
        return -1;
    }
  }
  for (e = 0; e < T5Q_MAX_DEG; e++) {
    for (s = 0; s < T5Q_SENT_I8; s++) {
      if (w->q[(size_t)e * (size_t)w->qstride + (size_t)w->z + (size_t)s] != (int8_t)0x5A)
        return -1;
    }
  }
  return 0;
}

void t5q_work_free(t5q_work *w) {
  if (!w)
    return;
  free(w->L);
  free(w->R);
  free(w->q);
  w->L = NULL;
  w->R = NULL;
  w->q = NULL;
}
