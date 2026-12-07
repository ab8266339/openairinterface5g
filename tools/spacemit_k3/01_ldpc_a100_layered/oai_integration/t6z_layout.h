/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef T6Z_LAYOUT_H
#define T6Z_LAYOUT_H
/*
 * T6z 私有上下文。尺寸来自 T5q 的 stride 和 sentinel，不包含 t5c_contract.h，
 * 也不包含 t6p_layout.h。T5c 公布的 L/R/q 装不下这份带 sentinel 的布局。
 *
 * 作者机器 Hal-Y9000P，2026-11-16。已写，未编译。NOT_RUN。
 */
#include "t5q_protocol.h"

#include <stddef.h>
#include <stdint.h>

enum {
  T6Z_TCM_MAP_SIZE = 0x300000,
  T6Z_TCM_BLOCK = 0x60000,
  T6Z_TCM_NBLOCK = 8,
  T6Z_TCM_NPAIR = 4,
  T6Z_HDR_BYTES = 128,
  T6Z_GAP_BYTES = 128,
  T6Z_TAIL_BYTES = 64,
  T6Z_DRAM_PAD = 128,
  T6Z_MAGIC = 0x54365A31u,
  T6Z_CANARY = 0x6A11C0DEu,
  T6Z_DEAD = 0xDEAD6A11u,
  T6Z_GUARD_BYTE = 0xA5u,
  T6Z_MAX_WORKERS = 8,
  T6Z_MAX_JOBS = 32,
  /* 一个作业就是一个码块。C 个码块是 C 个作业，不是 count=C。 */
  T6Z_MAX_COUNT = 1,
  T6Z_OPS_ABI = 1,
  /* 与 T6p 的 STUB=1、SMOKE=2、T5C=3 错开。本目录不伪装 T5C ABI。 */
  T6Z_OPS_V1024_MULTIZ = 4,
  /* 下面三个数是 T5c 已公布的字节数，只用于断言“T5c 布局更小”。不包含它的头。 */
  T6Z_T5C_PUBLISHED_L_BYTES = 104448,
  T6Z_T5C_PUBLISHED_R_BYTES = 121344,
  T6Z_T5C_PUBLISHED_Q_BYTES = 7296,
  T6Z_T5C_PUBLISHED_END = 233536
};

#define T6Z_ALIGN128(n) (((unsigned)(n) + 127u) & ~127u)
#define T6Z_LSTRIDE(z) (2u * (unsigned)(z) + (unsigned)T5Q_SENT_I16)
#define T6Z_RSTRIDE(z) ((unsigned)(z) + (unsigned)T5Q_SENT_I8)
#define T6Z_QSTRIDE(z) T6Z_RSTRIDE(z)
#define T6Z_L_BYTES(z) ((unsigned)T5Q_COL * T6Z_LSTRIDE(z) * 2u)
#define T6Z_R_BYTES(z) ((unsigned)T5Q_EDGES * T6Z_RSTRIDE(z))
#define T6Z_Q_BYTES(z) ((unsigned)T5Q_MAX_DEG * T6Z_QSTRIDE(z))
#define T6Z_OFF_L 128u
#define T6Z_OFF_R(z) T6Z_ALIGN128(T6Z_OFF_L + T6Z_L_BYTES(z) + (unsigned)T6Z_GAP_BYTES)
#define T6Z_OFF_Q(z) T6Z_ALIGN128(T6Z_OFF_R(z) + T6Z_R_BYTES(z) + (unsigned)T6Z_GAP_BYTES)
#define T6Z_OFF_END(z) (T6Z_OFF_Q(z) + T6Z_Q_BYTES(z) + (unsigned)T6Z_TAIL_BYTES)

_Static_assert(T5Q_COL == 68, "T5q columns");
_Static_assert(T5Q_EDGES == 316, "T5q edges");
_Static_assert(T5Q_MAX_DEG == 19, "T5q degree");
_Static_assert(T5Q_SENT_I16 == 8, "L sentinel words");
_Static_assert(T5Q_SENT_I8 == 16, "R/q sentinel bytes");
_Static_assert(T6Z_LSTRIDE(288) == 584 && T6Z_L_BYTES(288) == 79424, "Z288 L");
_Static_assert(T6Z_RSTRIDE(288) == 304 && T6Z_R_BYTES(288) == 96064, "Z288 R");
_Static_assert(T6Z_Q_BYTES(288) == 5776, "Z288 q");
_Static_assert(T6Z_OFF_R(288) == 79744 && T6Z_OFF_Q(288) == 176000, "Z288 off");
_Static_assert(T6Z_OFF_END(288) == 181840, "Z288 end");
_Static_assert(T6Z_LSTRIDE(352) == 712 && T6Z_L_BYTES(352) == 96832, "Z352 L");
_Static_assert(T6Z_RSTRIDE(352) == 368 && T6Z_R_BYTES(352) == 116288, "Z352 R");
_Static_assert(T6Z_Q_BYTES(352) == 6992, "Z352 q");
_Static_assert(T6Z_OFF_R(352) == 97152 && T6Z_OFF_Q(352) == 213632, "Z352 off");
_Static_assert(T6Z_OFF_END(352) == 220688, "Z352 end");
_Static_assert(T6Z_LSTRIDE(384) == 776 && T6Z_L_BYTES(384) == 105536, "Z384 L");
_Static_assert(T6Z_RSTRIDE(384) == 400 && T6Z_R_BYTES(384) == 126400, "Z384 R");
_Static_assert(T6Z_Q_BYTES(384) == 7600, "Z384 q");
_Static_assert(T6Z_OFF_R(384) == 105856 && T6Z_OFF_Q(384) == 232448, "Z384 off");
_Static_assert(T6Z_OFF_END(384) == 240112, "Z384 end");
_Static_assert(T6Z_L_BYTES(384) ==
                   T6Z_T5C_PUBLISHED_L_BYTES + (unsigned)T5Q_COL * (unsigned)T5Q_SENT_I16 * 2u,
               "L sentinel extra");
_Static_assert(T6Z_R_BYTES(384) ==
                   T6Z_T5C_PUBLISHED_R_BYTES + (unsigned)T5Q_EDGES * (unsigned)T5Q_SENT_I8,
               "R sentinel extra");
_Static_assert(T6Z_Q_BYTES(384) ==
                   T6Z_T5C_PUBLISHED_Q_BYTES + (unsigned)T5Q_MAX_DEG * (unsigned)T5Q_SENT_I8,
               "q sentinel extra");
_Static_assert(T6Z_T5C_PUBLISHED_END ==
                   128u + 104448u + 128u + 121344u + 128u + 7296u + 64u,
               "published T5c end");
_Static_assert(T6Z_OFF_END(384) > T6Z_T5C_PUBLISHED_END, "T5c layout is smaller");
_Static_assert(T6Z_OFF_END(288) < T6Z_OFF_END(352), "288 before 352");
_Static_assert(T6Z_OFF_END(352) < T6Z_OFF_END(384), "352 before 384");
_Static_assert(T6Z_OFF_END(384) <= (unsigned)T6Z_TCM_BLOCK, "Z384 fits one block");
_Static_assert(T6Z_TCM_BLOCK * T6Z_TCM_NBLOCK == T6Z_TCM_MAP_SIZE, "3 MiB");
_Static_assert(T6Z_TCM_NPAIR * 2 == T6Z_TCM_NBLOCK, "4 pairs");
_Static_assert((T6Z_OFF_L % 128u) == 0, "L align");

static inline int t6z_z_ok(int z) { return z == 224 || z == 288 || z == 352 || z == 384; }

static inline unsigned t6z_off_end(int z) {
  if (z == 224)
    return T6Z_OFF_END(224);
  if (z == 288)
    return T6Z_OFF_END(288);
  if (z == 352)
    return T6Z_OFF_END(352);
  if (z == 384)
    return T6Z_OFF_END(384);
  return 0;
}

#endif
