/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef __riscv_v_fixed_vlen
#error "d4_n1024_zvbc.c requires -mrvv-vector-bits=zvl"
#endif
_Static_assert(__riscv_v_fixed_vlen == 1024, "VLEN must be 1024");

#include "d4_abi.h"
#include <string.h>
#include <riscv_vector.h>

static void n1024_span_sadd_i8(int8_t *dst, const int8_t *src, uint32_t len) {
    uint32_t i = 0;
    while (i < len) {
        size_t vl = (len - i > 512u) ? 512u : (size_t)(len - i);
        vint8m4_t vd = __riscv_vle8_v_i8m4(dst + i, vl);
        vint8m4_t vs = __riscv_vle8_v_i8m4(src + i, vl);
        __riscv_vse8_v_i8m4(dst + i, __riscv_vsadd_vv_i8m4(vd, vs, vl), vl);
        i += (uint32_t)vl;
    }
}

/* Zero-vlseg Native-1024 Deinterleave + Saturating HARQ + Zvbb (vsm.v + vbrev8.v) Bit-Pack */
static void d4_n1024_rr_pack(const int8_t *llr_in, int8_t *harq_e,
                             const int8_t *harq_prev, int8_t *harq_out,
                             uint8_t *packed_bits, uint32_t E, uint8_t Qm, uint32_t Ncb) {
    uint32_t eqm = E / Qm;
    if (Qm == 2) {
        uint32_t i = 0;
        while (i < eqm) {
            size_t vl = (eqm - i > 256u) ? 256u : (size_t)(eqm - i);
            vuint8m4_t raw = __riscv_vle8_v_u8m4((const uint8_t *)(llr_in + 2u * i), 2u * vl);
            vuint16m4_t u16 = __riscv_vreinterpret_v_u8m4_u16m4(raw);
            vuint8m2_t c0 = __riscv_vncvt_x_x_w_u8m2(u16, vl);
            vuint8m2_t c1 = __riscv_vnsrl_wx_u8m2(u16, 8, vl);
            __riscv_vse8_v_i8m2(harq_e + 0u * eqm + i, __riscv_vreinterpret_v_u8m2_i8m2(c0), vl);
            __riscv_vse8_v_i8m2(harq_e + 1u * eqm + i, __riscv_vreinterpret_v_u8m2_i8m2(c1), vl);
            i += (uint32_t)vl;
        }
    } else if (Qm == 4) {
        uint32_t i = 0;
        while (i < eqm) {
            size_t vl = (eqm - i > 128u) ? 128u : (size_t)(eqm - i);
            vuint8m4_t raw = __riscv_vle8_v_u8m4((const uint8_t *)(llr_in + 4u * i), 4u * vl);
            vuint32m4_t u32 = __riscv_vreinterpret_v_u8m4_u32m4(raw);
            vuint16m2_t lo = __riscv_vncvt_x_x_w_u16m2(u32, vl);
            vuint16m2_t hi = __riscv_vnsrl_wx_u16m2(u32, 16, vl);
            __riscv_vse8_v_i8m1(harq_e + 0u * eqm + i, __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vncvt_x_x_w_u8m1(lo, vl)), vl);
            __riscv_vse8_v_i8m1(harq_e + 1u * eqm + i, __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vnsrl_wx_u8m1(lo, 8, vl)), vl);
            __riscv_vse8_v_i8m1(harq_e + 2u * eqm + i, __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vncvt_x_x_w_u8m1(hi, vl)), vl);
            __riscv_vse8_v_i8m1(harq_e + 3u * eqm + i, __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vnsrl_wx_u8m1(hi, 8, vl)), vl);
            i += (uint32_t)vl;
        }
    } else if (Qm == 6) {
        /* 16 symbols * 6 bytes = 96 bytes <= 128B single LMUL=1 register! One vrgather deinterleaves all 6 channels! */
        _Alignas(64) static const uint8_t deint96_tbl[128] = {
             0, 6,12,18,24,30,36,42,48,54,60,66,72,78,84,90,
             1, 7,13,19,25,31,37,43,49,55,61,67,73,79,85,91,
             2, 8,14,20,26,32,38,44,50,56,62,68,74,80,86,92,
             3, 9,15,21,27,33,39,45,51,57,63,69,75,81,87,93,
             4,10,16,22,28,34,40,46,52,58,64,70,76,82,88,94,
             5,11,17,23,29,35,41,47,53,59,65,71,77,83,89,95,
             0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
        };
        vuint8m1_t v_idx = __riscv_vle8_v_u8m1(deint96_tbl, 96);
        uint32_t i = 0;
        while (i + 16u <= eqm) {
            vuint8m1_t raw = __riscv_vle8_v_u8m1((const uint8_t *)(llr_in + 6u * i), 96);
            vint8m1_t g = __riscv_vreinterpret_v_u8m1_i8m1(__riscv_vrgather_vv_u8m1(raw, v_idx, 96));
            __riscv_vse8_v_i8m1(harq_e + 0u * eqm + i, g, 16);
            __riscv_vse8_v_i8m1(harq_e + 1u * eqm + i, __riscv_vslidedown_vx_i8m1(g, 16, 16), 16);
            __riscv_vse8_v_i8m1(harq_e + 2u * eqm + i, __riscv_vslidedown_vx_i8m1(g, 32, 16), 16);
            __riscv_vse8_v_i8m1(harq_e + 3u * eqm + i, __riscv_vslidedown_vx_i8m1(g, 48, 16), 16);
            __riscv_vse8_v_i8m1(harq_e + 4u * eqm + i, __riscv_vslidedown_vx_i8m1(g, 64, 16), 16);
            __riscv_vse8_v_i8m1(harq_e + 5u * eqm + i, __riscv_vslidedown_vx_i8m1(g, 80, 16), 16);
            i += 16u;
        }
        #pragma GCC novector
        for (; i < eqm; i++) {
            for (uint8_t c = 0; c < 6; c++) harq_e[c * eqm + i] = llr_in[6u * i + c];
        }
    }

    /* Saturating HARQ combine (512 bytes/vector at m4!) */
    uint32_t cp = 0;
    while (cp < Ncb) {
        size_t vl = (Ncb - cp > 512u) ? 512u : (size_t)(Ncb - cp);
        __riscv_vse8_v_i8m4(harq_out + cp, __riscv_vle8_v_i8m4(harq_prev + cp, vl), vl);
        cp += (uint32_t)vl;
    }
    uint32_t k = 0, ind = 0;
    while (k < E) {
        uint32_t span = (Ncb - ind < E - k) ? (Ncb - ind) : (E - k);
        n1024_span_sadd_i8(harq_out + ind, harq_e + k, span);
        k += span;
        ind += span;
        if (ind == Ncb) ind = 0;
    }

    /* Zvbb 512-bit / 128-bit Sign-Bit Pack: vmslt_vx_i8m4_b2 (512 bits = 64 bytes per instruction!) + vsm + vbrev8! */
    uint32_t p = 0;
    while (p + 512u <= Ncb) {
        uint8_t raw64[64] __attribute__((aligned(64)));
        vint8m4_t v = __riscv_vle8_v_i8m4(harq_out + p, 512);
        vbool2_t neg = __riscv_vmslt_vx_i8m4_b2(v, 0, 512);
        __riscv_vsm_v_b2(raw64, neg, 512);
        vuint8m1_t mb = __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(raw64, 64), 64);
        __riscv_vse8_v_u8m1(packed_bits + (p >> 3), mb, 64);
        p += 512u;
    }
    while (p < Ncb) {
        uint8_t raw16[16] __attribute__((aligned(16)));
        size_t vl = (Ncb - p > 128u) ? 128u : (size_t)(Ncb - p);
        size_t nb = (vl + 7u) >> 3;
        vint8m1_t v = __riscv_vle8_v_i8m1(harq_out + p, vl);
        vbool8_t neg = __riscv_vmslt_vx_i8m1_b8(v, 0, vl);
        __riscv_vsm_v_b8(raw16, neg, vl);
        vuint8m1_t mb = __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(raw16, nb), nb);
        __riscv_vse8_v_u8m1(packed_bits + (p >> 3), mb, nb);
        p += (uint32_t)vl;
    }
    if ((Ncb & 7u) != 0u) {
        packed_bits[Ncb >> 3] &= (uint8_t)(0xFFu << (8u - (Ncb & 7u)));
    }
}

static inline uint32_t n1024_barrett_64_to_24(uint64_t t, uint64_t mu64, uint64_t poly) {
    uint64_t t1 = t >> 24;
    uint64_t q_lo, q_hi, p_lo;
    __asm__("clmul %0, %1, %2" : "=r"(q_lo) : "r"(t1), "r"(mu64));
    __asm__("clmulh %0, %1, %2" : "=r"(q_hi) : "r"(t1), "r"(mu64));
    uint64_t q = (q_hi << 24) | (q_lo >> 40);
    __asm__("clmul %0, %1, %2" : "=r"(p_lo) : "r"(q), "r"(poly));
    return (uint32_t)((t ^ p_lo) & 0xFFFFFFULL);
}

static inline uint64_t tree_xor16_u64m1(vuint64m1_t v) {
    v = __riscv_vxor_vv_u64m1(v, __riscv_vslidedown_vx_u64m1(v, 8, 8), 8);
    v = __riscv_vxor_vv_u64m1(v, __riscv_vslidedown_vx_u64m1(v, 4, 4), 4);
    v = __riscv_vxor_vv_u64m1(v, __riscv_vslidedown_vx_u64m1(v, 2, 2), 2);
    v = __riscv_vxor_vv_u64m1(v, __riscv_vslidedown_vx_u64m1(v, 1, 1), 1);
    return __riscv_vmv_x_s_u64m1_u64(v);
}

/* NEW: A100 Native-1024 Zvbc 16-lane x 64-bit (128-byte block) parallel GF(2) CRC-24A! */
static uint32_t d4_zvbc_crc24a_128b(const d4_crc24a_consts_t *c, const uint8_t *data, size_t len) {
    if (len < 128) {
        uint32_t crc = 0;
        for (size_t i = 0; i < len; i++) {
            crc = ((crc << 8) & 0xFFFFFFu) ^ c->lut[((crc >> 16) ^ data[i]) & 0xFFu];
        }
        return crc;
    }

    const uint64_t k1024 = c->k1024;
    const uint64_t k64   = c->k64;

    vuint64m1_t acc = __riscv_vrev8_v_u64m1(__riscv_vle64_v_u64m1((const uint64_t *)data, 16), 16);
    size_t pos = 128;

    while (pos + 128 <= len) {
        vuint64m1_t blk = __riscv_vrev8_v_u64m1(__riscv_vle64_v_u64m1((const uint64_t *)(data + pos), 16), 16);
        vuint64m1_t lo  = __riscv_vclmul_vx_u64m1(acc, k1024, 16);
        vuint64m1_t hi  = __riscv_vclmulh_vx_u64m1(acc, k1024, 16);
        vuint64m1_t red = __riscv_vclmul_vx_u64m1(hi, k64, 16);
        acc = __riscv_vxor_vv_u64m1(blk, __riscv_vxor_vv_u64m1(lo, red, 16), 16);
        pos += 128;
    }

    /* Fold 16 x 64b lanes to a single 64-bit polynomial via vclmul.vv + log2 vslidedown tree XOR */
    vuint64m1_t vkf  = __riscv_vle64_v_u64m1(c->k_final16, 16);
    vuint64m1_t flo  = __riscv_vclmul_vv_u64m1(acc, vkf, 16);
    vuint64m1_t fhi  = __riscv_vclmulh_vv_u64m1(acc, vkf, 16);
    vuint64m1_t fred = __riscv_vxor_vv_u64m1(flo, __riscv_vclmul_vx_u64m1(fhi, k64, 16), 16);
    uint64_t total64 = tree_xor16_u64m1(fred);
    uint32_t crc     = n1024_barrett_64_to_24(total64, c->mu64, c->poly);

    while (pos < len) {
        crc = ((crc << 8) & 0xFFFFFFu) ^ c->lut[((crc >> 16) ^ data[pos++]) & 0xFFu];
    }
    return crc;
}

/* NEW: 4-Way LMUL=4 (64-lane x 64b = 512-byte / 4096-bit block!) Zvbc CRC-24A! */
static uint32_t d4_zvbc_crc24a_256b(const d4_crc24a_consts_t *c, const uint8_t *data, size_t len) {
    if (len < 512) {
        if (len < 256) return d4_zvbc_crc24a_128b(c, data, len);
        const uint64_t k2048 = c->k2048, k1024 = c->k1024, k64 = c->k64;
        vuint64m2_t acc2 = __riscv_vrev8_v_u64m2(__riscv_vle64_v_u64m2((const uint64_t *)data, 32), 32);
        size_t p2 = 256;
        while (p2 + 256 <= len) {
            vuint64m2_t blk2 = __riscv_vrev8_v_u64m2(__riscv_vle64_v_u64m2((const uint64_t *)(data + p2), 32), 32);
            vuint64m2_t lo2  = __riscv_vclmul_vx_u64m2(acc2, k2048, 32);
            vuint64m2_t hi2  = __riscv_vclmulh_vx_u64m2(acc2, k2048, 32);
            acc2 = __riscv_vxor_vv_u64m2(blk2, __riscv_vxor_vv_u64m2(lo2, __riscv_vclmul_vx_u64m2(hi2, k64, 32), 32), 32);
            p2 += 256;
        }
        vuint64m1_t a0 = __riscv_vget_v_u64m2_u64m1(acc2, 0);
        vuint64m1_t a1 = __riscv_vget_v_u64m2_u64m1(acc2, 1);
        vuint64m1_t acc = __riscv_vxor_vv_u64m1(a1, __riscv_vxor_vv_u64m1(__riscv_vclmul_vx_u64m1(a0, k1024, 16),
                          __riscv_vclmul_vx_u64m1(__riscv_vclmulh_vx_u64m1(a0, k1024, 16), k64, 16), 16), 16);
        vuint64m1_t vkf = __riscv_vle64_v_u64m1(c->k_final16, 16);
        vuint64m1_t fred = __riscv_vxor_vv_u64m1(__riscv_vclmul_vv_u64m1(acc, vkf, 16),
                           __riscv_vclmul_vx_u64m1(__riscv_vclmulh_vv_u64m1(acc, vkf, 16), k64, 16), 16);
        uint32_t crc = n1024_barrett_64_to_24(tree_xor16_u64m1(fred), c->mu64, c->poly);
        while (p2 < len) crc = ((crc << 8) & 0xFFFFFFu) ^ c->lut[((crc >> 16) ^ data[p2++]) & 0xFFu];
        return crc;
    }

    const uint64_t k4096 = c->k4096;
    const uint64_t k2048 = c->k2048;
    const uint64_t k1024 = c->k1024;
    const uint64_t k64   = c->k64;

    vuint64m4_t acc4 = __riscv_vrev8_v_u64m4(__riscv_vle64_v_u64m4((const uint64_t *)data, 64), 64);
    size_t pos = 512;

    while (pos + 512 <= len) {
        vuint64m4_t blk4 = __riscv_vrev8_v_u64m4(__riscv_vle64_v_u64m4((const uint64_t *)(data + pos), 64), 64);
        vuint64m4_t lo4  = __riscv_vclmul_vx_u64m4(acc4, k4096, 64);
        vuint64m4_t hi4  = __riscv_vclmulh_vx_u64m4(acc4, k4096, 64);
        vuint64m4_t r4   = __riscv_vclmul_vx_u64m4(hi4, k64, 64);
        acc4 = __riscv_vxor_vv_u64m4(blk4, __riscv_vxor_vv_u64m4(lo4, r4, 64), 64);
        pos += 512;
    }

    /* Fold 64 lanes -> 32 lanes -> 16 lanes */
    vuint64m2_t hi32 = __riscv_vget_v_u64m4_u64m2(acc4, 0);
    vuint64m2_t lo32 = __riscv_vget_v_u64m4_u64m2(acc4, 1);
    vuint64m2_t acc2 = __riscv_vxor_vv_u64m2(lo32,
        __riscv_vxor_vv_u64m2(__riscv_vclmul_vx_u64m2(hi32, k2048, 32),
                              __riscv_vclmul_vx_u64m2(__riscv_vclmulh_vx_u64m2(hi32, k2048, 32), k64, 32), 32), 32);

    if (pos + 256 <= len) {
        vuint64m2_t blk2 = __riscv_vrev8_v_u64m2(__riscv_vle64_v_u64m2((const uint64_t *)(data + pos), 32), 32);
        acc2 = __riscv_vxor_vv_u64m2(blk2,
            __riscv_vxor_vv_u64m2(__riscv_vclmul_vx_u64m2(acc2, k2048, 32),
                                  __riscv_vclmul_vx_u64m2(__riscv_vclmulh_vx_u64m2(acc2, k2048, 32), k64, 32), 32), 32);
        pos += 256;
    }

    vuint64m1_t a0 = __riscv_vget_v_u64m2_u64m1(acc2, 0);
    vuint64m1_t a1 = __riscv_vget_v_u64m2_u64m1(acc2, 1);
    vuint64m1_t acc = __riscv_vxor_vv_u64m1(a1,
        __riscv_vxor_vv_u64m1(__riscv_vclmul_vx_u64m1(a0, k1024, 16),
                              __riscv_vclmul_vx_u64m1(__riscv_vclmulh_vx_u64m1(a0, k1024, 16), k64, 16), 16), 16);

    if (pos + 128 <= len) {
        vuint64m1_t blk = __riscv_vrev8_v_u64m1(__riscv_vle64_v_u64m1((const uint64_t *)(data + pos), 16), 16);
        acc = __riscv_vxor_vv_u64m1(blk,
            __riscv_vxor_vv_u64m1(__riscv_vclmul_vx_u64m1(acc, k1024, 16),
                                  __riscv_vclmul_vx_u64m1(__riscv_vclmulh_vx_u64m1(acc, k1024, 16), k64, 16), 16), 16);
        pos += 128;
    }

    vuint64m1_t vkf  = __riscv_vle64_v_u64m1(c->k_final16, 16);
    vuint64m1_t flo  = __riscv_vclmul_vv_u64m1(acc, vkf, 16);
    vuint64m1_t fhi  = __riscv_vclmulh_vv_u64m1(acc, vkf, 16);
    vuint64m1_t fred = __riscv_vxor_vv_u64m1(flo, __riscv_vclmul_vx_u64m1(fhi, k64, 16), 16);
    uint64_t total64 = tree_xor16_u64m1(fred);
    uint32_t crc     = n1024_barrett_64_to_24(total64, c->mu64, c->poly);

    while (pos < len) {
        crc = ((crc << 8) & 0xFFFFFFu) ^ c->lut[((crc >> 16) ^ data[pos++]) & 0xFFu];
    }
    return crc;
}

int d4_n1024_fill_ops(d4_vec_ops_t *ops) {
    if (!ops) return -1;
    ops->rr_pack = d4_n1024_rr_pack;
    ops->crc24a_128b = d4_zvbc_crc24a_128b;
    ops->crc24a_256b = d4_zvbc_crc24a_256b;
    return 0;
}
