/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * f43 计划。不是 t2c_plan，不能互相转换。
 * init 与 cost 在 rv64gc 翻译单元。f43_dft 只在 libf43_hot.so。
 * 计划由调用方持有。init 与 dft 都不申请堆内存。
 */
#ifndef F43_PLAN_H
#define F43_PLAN_H

#include "q15_contract.h"

enum {
  F43_MAX_INDEXED = 3,
  F43_MAX_CONTIG = 3,
  F43_MAX_NBF = T2C_MAX_N / 4,
  F43_VL = 64,
  F43_MAGIC = 0x46343301,
  F43_ABI = 1,
  F43_KIND_INDEXED = 0,
  F43_KIND_CONTIG = 1
};

typedef struct f43_stage {
  int32_t m;
  int32_t mh;
  int32_t block;
  int32_t kind;
  int32_t slot;
  int32_t span;
} f43_stage;

typedef struct f43_plan {
  uint32_t magic;
  uint32_t abi;
  int32_t n;
  int32_t sign;
  int32_t ns;
  int32_t radix2;
  int32_t log2n;
  int32_t ready;
  uint32_t twiddle_clips;
  int32_t n_indexed;
  int32_t n_contig;
  f43_stage stage[T2C_MAX_STAGES];
  uint16_t perm_re[T2C_MAX_N];
  uint16_t perm_im[T2C_MAX_N];
  uint16_t ix_o0[F43_MAX_INDEXED][F43_MAX_NBF];
  uint16_t ix_ov[F43_MAX_INDEXED][F43_MAX_NBF];
  uint16_t ix_o1[F43_MAX_INDEXED][F43_MAX_NBF];
  uint16_t ix_o3[F43_MAX_INDEXED][F43_MAX_NBF];
  int16_t ix_w0r[F43_MAX_INDEXED][F43_MAX_NBF];
  int16_t ix_w0i[F43_MAX_INDEXED][F43_MAX_NBF];
  int16_t ix_wjr[F43_MAX_INDEXED][F43_MAX_NBF];
  int16_t ix_wji[F43_MAX_INDEXED][F43_MAX_NBF];
  int16_t cg_w0r[F43_MAX_CONTIG][T2C_MAX_MH];
  int16_t cg_w0i[F43_MAX_CONTIG][T2C_MAX_MH];
  int16_t cg_wjr[F43_MAX_CONTIG][T2C_MAX_MH];
  int16_t cg_wji[F43_MAX_CONTIG][T2C_MAX_MH];
} f43_plan;

/* logical_tables_bytes counts the scalar header and logically used table entries.
 * It is not memory traffic: init first zeroes the entire reserved plan. */
typedef struct f43_cost {
  uint32_t bytes_reserved;
  uint32_t bytes_perm_used;
  uint32_t bytes_indexed_used;
  uint32_t bytes_contig_used;
  uint32_t logical_tables_bytes;
  int32_t perm_tiles_full;
  int32_t perm_tiles_tail;
  int32_t indexed_tiles_full;
  int32_t indexed_tiles_tail;
  int32_t contig_tiles_full;
  int32_t contig_tiles_tail;
} f43_cost;

_Static_assert(F43_MAX_NBF == 1024, "nbf");
_Static_assert(T2C_MAX_STAGES == 6, "stages");
_Static_assert(F43_VL == 64, "tile");
_Static_assert(sizeof(((f43_plan *)0)->perm_re) == (size_t)T2C_MAX_N * 2u, "perm");
_Static_assert(sizeof(((f43_plan *)0)->ix_o0) == (size_t)F43_MAX_INDEXED * (size_t)F43_MAX_NBF * 2u, "ix");
_Static_assert(offsetof(f43_plan, perm_re) % 2u == 0u, "perm align");
_Static_assert(offsetof(f43_plan, ix_o0) % 2u == 0u, "ix align");
_Static_assert(offsetof(f43_plan, ix_w0r) % 2u == 0u, "tw align");
_Static_assert(offsetof(f43_plan, cg_w0r) % 2u == 0u, "cg align");

static inline int __attribute__((unused)) f43_extents_overlap(const void *a, size_t a_bytes, const void *b,
                                                             size_t b_bytes)
{
  uintptr_t aa;
  uintptr_t bb;
  uintptr_t a_end;
  uintptr_t b_end;
  if (a_bytes == 0 || b_bytes == 0)
    return 0;
  aa = (uintptr_t)a;
  bb = (uintptr_t)b;
  if (a_bytes > UINTPTR_MAX - aa || b_bytes > UINTPTR_MAX - bb)
    return 1;
  a_end = aa + a_bytes;
  b_end = bb + b_bytes;
  if (aa >= b_end || bb >= a_end)
    return 0;
  return 1;
}

int f43_plan_init(f43_plan *plan, int n, int sign);
int f43_plan_cost(const f43_plan *plan, f43_cost *cost);
int f43_dft(const f43_plan *plan, const int16_t *in, int16_t *out, t2c_info *info);

#endif
