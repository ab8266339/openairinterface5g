/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * f63_fft_v1024 — K3 A100（VLEN=1024）上的定点长度 Stockham FFT。
 *
 * 状态（2026-11-17，会话机只写文件）：已写，未编译，未上板。
 * 不要在 Windows 上编译，不要在 X100 上跑 f63_fft_v1024.c 这份二进制。
 *
 * 数学约定与 k3port/T2a/dfts_spacemit.c 的 dft_implementation 相同：
 *   输入输出都是交织 int16 IQ：[re0, im0, re1, im1, ...]，长度 2*N。
 *   sign = -1  正变换  X[k] = (1/sqrt(N)) * sum_n x[n] * exp(-2*pi*i*n*k/N)
 *   sign = +1  逆变换  x[n] = (1/sqrt(N)) * sum_k X[k] * exp(+2*pi*i*n*k/N)
 * 1/sqrt(N) 只在最后一次 f32→int32（RNE）→饱和到 int16 时乘进去。
 * scale_flag 整段丢掉，与 dfts_spacemit.c 一致。
 *
 * 计划由调用方持有，init 与 run 都不申请堆内存。
 * 类型对齐是 64 字节：栈上和全局对象由编译器对齐；
 * 堆上要自己 aligned_alloc(64, sizeof(f63_fft_v1024_plan))。
 * init 发现计划指针不是 64 字节对齐就返回 -1，不写。
 *
 * 两份翻译单元不要编成一个二进制里的同一套 march：
 *   f63_fft_v1024_plan.c
 *     gcc -O2 -march=rv64gc -fno-tree-vectorize -fno-lto -c f63_fft_v1024_plan.c
 *   f63_fft_v1024.c
 *     gcc -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc \
 *         -mrvv-vector-bits=zvl -fno-lto -c f63_fft_v1024.c
 * 计划单元不需要 -lm（旋转因子不用 libm）。
 * run 只许在 A100 上调用（csrr 0xc22 == 128）。vlenb 不对时返回 -2，
 * 并且在此之前不执行任何向量指令。
 *
 * 本头文件是 C11，给 -march=rv64gc 的宿主用，不含 <riscv_vector.h>。
 */
#ifndef F63_FFT_V1024_H
#define F63_FFT_V1024_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  F63_FFT_V1024_OK = 0,
  F63_FFT_V1024_EINVAL = -1,
  F63_FFT_V1024_EBADVLEN = -2,
  /* 'F63' + 0x01。未 init 的栈垃圾撞上这个值的概率可以忽略。 */
  F63_FFT_V1024_MAGIC = 0x46363301,
  /* tools_defs.h / dfts_spacemit.c 的 k_sizes：下标 37 是 1024，50 是 2048。 */
  F63_FFT_V1024_OAI_N1024 = 37,
  F63_FFT_V1024_OAI_N2048 = 50
};

/*
 * 旋转因子按蝶形下标 t 排成单位步长，供 f32m2 / vl=64 直接 vle32。
 * w*r[s][t]、w*i[s][t]：1024 点 Stockham 基-4 的第 s 级（s = 0..4）、蝶形 t。
 *   q = 4^s，L = 1024/q，j = t/q，r = 1,2,3
 *   W_r = exp(sign * 2*pi*i * j * r / L) = cos(alpha) + i*sign*sin(alpha)
 *   alpha = 2*pi*j*r/L
 * 输出 0 的旋转因子恒为 1，不存。
 * N=2048 先做一级基-2，两个 1024 点半边共用上面这套基-4 表。
 * r2w*[q]：W = exp(sign * 2*pi*i * q / 2048)，q = 0..1023。N=1024 时这两张表为 0。
 *
 * 第一个成员 _Alignas(64)，后面每张表的字节数都是 64 的倍数，
 * 所以计划对象 64 字节对齐时，每张表的首地址也是 64 字节对齐。
 */
typedef struct f63_fft_v1024_plan {
  _Alignas(64) float w1r[5][256];
  float w1i[5][256];
  float w2r[5][256];
  float w2i[5][256];
  float w3r[5][256];
  float w3i[5][256];
  float r2wr[1024];
  float r2wi[1024];
  uint32_t magic;
  int32_t n;
  int32_t sign;
  float scale;
} f63_fft_v1024_plan;

_Static_assert(_Alignof(f63_fft_v1024_plan) >= 64, "plan align");
_Static_assert(offsetof(f63_fft_v1024_plan, w1r) == 0, "w1r");
_Static_assert(offsetof(f63_fft_v1024_plan, w1i) % 64 == 0, "w1i");
_Static_assert(offsetof(f63_fft_v1024_plan, w2r) % 64 == 0, "w2r");
_Static_assert(offsetof(f63_fft_v1024_plan, w2i) % 64 == 0, "w2i");
_Static_assert(offsetof(f63_fft_v1024_plan, w3r) % 64 == 0, "w3r");
_Static_assert(offsetof(f63_fft_v1024_plan, w3i) % 64 == 0, "w3i");
_Static_assert(offsetof(f63_fft_v1024_plan, r2wr) % 64 == 0, "r2wr");
_Static_assert(offsetof(f63_fft_v1024_plan, r2wi) % 64 == 0, "r2wi");
_Static_assert(sizeof(((f63_fft_v1024_plan *)0)->w1r) == 5u * 256u * 4u, "w1r bytes");
_Static_assert(sizeof(((f63_fft_v1024_plan *)0)->r2wr) == 1024u * 4u, "r2 bytes");
_Static_assert(sizeof(f63_fft_v1024_plan) % 64u == 0u, "plan size");

/* 0 成功；-1 参数不合法（空指针、n 不是 1024/2048、sign 不是 ±1、计划未对齐）。 */
int f63_fft_v1024_plan_init(f63_fft_v1024_plan *plan, int n, int sign);

/*
 * 0 成功；-1 参数不合法或计划未 init；-2 硬件 vlenb != 128。
 * in_iq 与 out_iq 可以是同一块（先全部升成 f32 再写回）。
 * 各自长度是 2*plan->n 个 int16，至少 2 字节对齐。
 */
int f63_fft_v1024_run(const f63_fft_v1024_plan *plan, const int16_t *in_iq, int16_t *out_iq);

/*
 * 连续跑 n_syms 个 OFDM 符号。旋转因子和指令留在 L1，frm 只在整批前后切换一次。
 * n_syms == 0 返回 0。任一符号指针不合法则整批不动、返回 -1。
 */
int f63_fft_v1024_run_batch(const f63_fft_v1024_plan *plan,
                            const int16_t *const *in_syms,
                            int16_t *const *out_syms,
                            int n_syms);

/*
 * OAI dft_implementation / idft_implementation 的同形包装。
 * 参数顺序与 oai 一致，只多一个已经 init 好的计划。
 * sizeidx 37 → N=1024，50 → N=2048。scale_flag 丢掉。
 * dft 要求 plan->sign == -1，idft 要求 plan->sign == +1，且 plan->n 与 sizeidx 一致。
 * 不导出无前缀的 dft_implementation，避免和 libdfts_spacemit 撞符号。
 */
int f63_fft_v1024_dft_implementation(const f63_fft_v1024_plan *plan,
                                    uint8_t sizeidx,
                                    int16_t *input,
                                    int16_t *output,
                                    unsigned char scale_flag);
int f63_fft_v1024_idft_implementation(const f63_fft_v1024_plan *plan,
                                     uint8_t sizeidx,
                                     int16_t *input,
                                     int16_t *output,
                                     unsigned char scale_flag);

#ifdef __cplusplus
}
#endif

#endif /* F63_FFT_V1024_H */
