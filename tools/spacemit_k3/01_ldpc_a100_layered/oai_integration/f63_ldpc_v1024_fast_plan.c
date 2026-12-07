/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "f63_ldpc_v1024_fast.h"

#include <string.h>

#if defined(__riscv_v)
#error "f63_ldpc_v1024_fast_plan.c must be compiled -march=rv64gc without V"
#endif

/* Z tiles are fixed so every column load of length vl stays inside the 2*z mirror.
 * 224 -> 128+96, 288 -> 128+128+32, 352 -> 128+128+96, 384 -> 128+128+128.
 */
static int f63_fill_tiles(int z, int *ntiles, int *z0, int *vl) {
  int t;
  if (z == 224) {
    *ntiles = 2;
    z0[0] = 0;
    vl[0] = 128;
    z0[1] = 128;
    vl[1] = 96;
    z0[2] = 0;
    vl[2] = 0;
  } else if (z == 288) {
    *ntiles = 3;
    z0[0] = 0;
    vl[0] = 128;
    z0[1] = 128;
    vl[1] = 128;
    z0[2] = 256;
    vl[2] = 32;
  } else if (z == 352) {
    *ntiles = 3;
    z0[0] = 0;
    vl[0] = 128;
    z0[1] = 128;
    vl[1] = 128;
    z0[2] = 256;
    vl[2] = 96;
  } else if (z == 384) {
    *ntiles = 3;
    z0[0] = 0;
    vl[0] = 128;
    z0[1] = 128;
    vl[1] = 128;
    z0[2] = 256;
    vl[2] = 128;
  } else {
    return -1;
  }
  for (t = 0; t < F63_LDPC_FAST_TILES; t++) {
    if (z0[t] < 0 || vl[t] < 0 || vl[t] > F63_LDPC_FAST_VMAX)
      return -1;
    if ((z0[t] & 7) != 0 || (vl[t] != 0 && (vl[t] & 7) != 0))
      return -1;
  }
  if (z0[0] != 0)
    return -1;
  {
    int sum = 0;
    int prev = 0;
    for (t = 0; t < *ntiles; t++) {
      if (vl[t] <= 0 || z0[t] != prev)
        return -1;
      prev += vl[t];
      sum += vl[t];
    }
    if (sum != z)
      return -1;
  }
  return 0;
}

static int f63_bind_edge(f63_fast_edge *fe, int col, int shift, int edge_id, int z, int lstride,
                         int rstride, const int *z0, const int *vl, int ntiles) {
  int t;
  int base;
  if (col < 0 || col >= T5Q_COL || shift < 0 || shift >= z)
    return -1;
  base = col * lstride;
  fe->col = (uint16_t)col;
  fe->shift = (uint16_t)shift;
  fe->l_off_s = (int32_t)base + shift;
  fe->r_off = (int32_t)edge_id * rstride;
  for (t = 0; t < F63_LDPC_FAST_TILES; t++) {
    f63_fast_tile *tl = &fe->tile[t];
    int start;
    int len;
    if (t >= ntiles || vl[t] == 0) {
      tl->l_off_tile = 0;
      tl->r_off_tile = 0;
      tl->wrap_mode = 0;
      tl->nlo = 0;
      continue;
    }
    len = vl[t];
    start = shift + z0[t];
    if (start < 0 || start + len > 2 * z)
      return -1;
    tl->l_off_tile = fe->l_off_s + z0[t];
    tl->r_off_tile = fe->r_off + z0[t];
    if (tl->l_off_tile < base || tl->l_off_tile + len > base + 2 * z)
      return -1;
    if (tl->r_off_tile < fe->r_off || tl->r_off_tile + len > fe->r_off + z)
      return -1;
    if (start + len <= z) {
      tl->wrap_mode = 0;
      tl->nlo = 0;
    } else if (start >= z) {
      tl->wrap_mode = 1;
      tl->nlo = 0;
    } else {
      int nlo = z - start;
      if (nlo <= 0 || nlo >= len)
        return -1;
      tl->wrap_mode = 2;
      tl->nlo = (int16_t)nlo;
    }
  }
  return 0;
}

int f63_ldpc_fast_plan_init(f63_ldpc_fast_plan *fp, const t5q_graph *g, int lstride, int rstride) {
  int z;
  int r;
  int edge_id;
  if (!fp || !g)
    return -1;
  memset(fp, 0, sizeof *fp);
  z = g->z;
  if (z != 224 && z != 288 && z != 352 && z != 384)
    return -1;
  if (lstride != 2 * z + T5Q_SENT_I16 || rstride != z + T5Q_SENT_I8)
    return -1;
  if (g->nedges != T5Q_EDGES)
    return -1;
  if (f63_fill_tiles(z, &fp->ntiles, fp->z0, fp->vl) != 0)
    return -1;
  fp->z = z;
  fp->lstride = lstride;
  fp->rstride = rstride;
  edge_id = 0;
  for (r = 0; r < T5Q_ROW; r++) {
    const t5q_layer *src = &g->legacy[r];
    f63_fast_row *dst = &fp->row[r];
    int e;
    int deg = (int)src->deg;
    if (deg < 2 || deg > T5Q_MAX_DEG)
      return -1;
    dst->deg = (uint8_t)deg;
    dst->edge0 = (uint16_t)edge_id;
    dst->pad = 0;
    for (e = 0; e < deg; e++) {
      int col = (int)src->e[e].col;
      int shift = (int)src->e[e].shift;
      if (f63_bind_edge(&dst->e[e], col, shift, edge_id, z, lstride, rstride, fp->z0, fp->vl,
                        fp->ntiles) != 0)
        return -1;
      edge_id++;
    }
  }
  if (edge_id != T5Q_EDGES || edge_id != g->nedges)
    return -1;
  fp->nedges = edge_id;
  return 0;
}
