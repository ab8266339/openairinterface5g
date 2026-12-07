/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F63_LDPC_ABI_H
#define F63_LDPC_ABI_H

#include "t5q_dec.h"
typedef struct t5q_native_plan_f41 t5q_native_plan_f41; /* opaque; unused by f63_ldpc_v1024_fast */
#include <stddef.h>
#include <stdint.h>

typedef struct f63_ldpc_ops {
  int (*prepare_i8)(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w,
                    const int8_t *llr, size_t llr_count);
  int (*kernel)(const t5q_graph *g, const t5q_native_plan_f41 *plan, t5q_work *w, int iters);
  int (*export_packed)(const t5q_graph *g, const t5q_native_plan_f41 *plan, const t5q_work *w,
                       uint8_t *dst, size_t dst_cap, int k_bits, int f_bits);
  int (*mirrors_ok)(const t5q_work *w);
  int (*sentinels_ok)(const t5q_work *w);
} f63_ldpc_ops;

int f63_scalar_fill_ops(f63_ldpc_ops *ops);
int f63_vla_fill_ops(f63_ldpc_ops *ops);
int f63_v1024_fill_ops(f63_ldpc_ops *ops);

#endif
