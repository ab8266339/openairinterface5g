/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * T2c 契约。这里只有常量、计划和地址区间原型，没有蝶形实现。
 * 标量、可变向量长度、固定 1024 位各自实现同一份文字契约，不共用蝶形函数。
 * t2c_extents_overlap 的原型在这里，函数体在每个实现文件里各有一份。
 *
 * 数学目标：正变换 sign=-1，逆变换 sign=+1，两边都乘 1/sqrt(N)。
 *   X[k] = 1/sqrt(N) * sum_n x[n] * exp(sign * 2πi * k * n / N)
 * 与 OAI / T2a 的系数方向一致。这不是 T2b 的未缩放 int32 基 2。
 *
 * 已实现的定点约定（三份核相同，不改算术去迁就门限）：
 * 样本保持 int16。复数乘在 int64 里做，半值远离 0，再算术右移 15。
 * 因此乘法的除数是 32768，不是 32767。
 * 旋转因子存储码按 llrint(32767*cos/sin) 生成，使用时的系数是 T/32768。
 * 精确码 ±32767 和 ±i（实部 0、虚部 ±32767）不走乘法，当作 ±1 和 ±i。
 * j==0 存成 (32767, 0)，命中这条旁路。
 * 奇数 log2 的基 2 先乘 23170，再做同一个 >>15，系数是 23170/32768。
 * 融合基 4 只做一次半值远离 0 的除 2，分母是 2。
 * 32767 是单位幅度的存储码，不是乘法分母。
 *
 * 计划由调用方持有。t2c_plan_init_* 写完并把 ready 置 1 之后，变换只读计划。
 * 变换不写计划里的旋转因子或计数。饱和计数只进调用方的 t2c_info。
 * 每个线程使用自己的计划，或者只读共享一份已经发布的计划。
 * 发布点是 init 返回之后，并且要有线程同步（例如创建线程或条件变量）。
 * 同一份计划的并发 init 不支持。不在变换外包全局锁；那会把调用串行化。
 * 计划约 49KB，放在调用方分配的内存里，不作为文件内静态表。
 * 可变向量长度的 vlmax 每次调用在栈上计算，不放进计划，计划可以跨 VLEN 不同的核只读使用其旋转因子。
 */
#ifndef T2C_Q15_CONTRACT_H
#define T2C_Q15_CONTRACT_H

#include <stddef.h>
#include <stdint.h>

enum {
  T2C_MAX_N = 4096,
  T2C_MIN_N = 32,
  T2C_MAX_STAGES = 6,
  T2C_MAX_MH = 1024,
  T2C_Q15_ONE = 32767,
  T2C_INV_SQRT2_Q15 = 23170,
  T2C_OK = 0,
  T2C_ERR_N = -1,
  T2C_ERR_VLEN = -2,
  T2C_ERR_NULL = -3,
  T2C_ERR_SIGN = -4,
  T2C_ERR_VL = -5,
  T2C_ERR_INDEX = -6
};

typedef struct t2c_info {
  uint64_t sat_events;
  uint32_t twiddle_clips;
} t2c_info;

typedef struct t2c_plan {
  int n;
  int sign;
  int ns;
  int radix2;
  int ready;
  int small_m[T2C_MAX_STAGES];
  int mh[T2C_MAX_STAGES];
  int block[T2C_MAX_STAGES];
  uint32_t twiddle_clips;
  int16_t w0r[T2C_MAX_STAGES][T2C_MAX_MH];
  int16_t w0i[T2C_MAX_STAGES][T2C_MAX_MH];
  int16_t wjr[T2C_MAX_STAGES][T2C_MAX_MH];
  int16_t wji[T2C_MAX_STAGES][T2C_MAX_MH];
} t2c_plan;

/* 半开字节区间 [addr, addr+bytes)。长度为 0 则不相交。
 * 用 uintptr_t 比较。加法会溢出时返回 1，调用方改走暂存副本。
 * 相邻（一端等于另一端）返回 0。同一缓冲区和部分重叠返回 1。
 */
int t2c_extents_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes);

#endif /* T2C_Q15_CONTRACT_H */
