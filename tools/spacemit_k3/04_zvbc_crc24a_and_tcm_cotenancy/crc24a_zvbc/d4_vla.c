/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "d4_abi.h"
#include <string.h>
#include <riscv_vector.h>

static void vla_span_sadd_i8(int8_t *dst, const int8_t *src, uint32_t len) {
    uint32_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m4(len - i);
        vint8m4_t vd = __riscv_vle8_v_i8m4(dst + i, vl);
        vint8m4_t vs = __riscv_vle8_v_i8m4(src + i, vl);
        __riscv_vse8_v_i8m4(dst + i, __riscv_vsadd_vv_i8m4(vd, vs, vl), vl);
        i += (uint32_t)vl;
    }
}

static void d4_vla_rr_pack(const int8_t *llr_in, int8_t *harq_e,
                           const int8_t *harq_prev, int8_t *harq_out,
                           uint8_t *packed_bits, uint32_t E, uint8_t Qm, uint32_t Ncb) {
    uint32_t eqm = E / Qm;
    uint32_t i = 0;
    if (Qm == 2) {
        while (i < eqm) {
            size_t vl = __riscv_vsetvl_e8m2(eqm - i);
            vint8m2x2_t s = __riscv_vlseg2e8_v_i8m2x2(llr_in + 2u * i, vl);
            __riscv_vse8_v_i8m2(harq_e + 0u * eqm + i, __riscv_vget_v_i8m2x2_i8m2(s, 0), vl);
            __riscv_vse8_v_i8m2(harq_e + 1u * eqm + i, __riscv_vget_v_i8m2x2_i8m2(s, 1), vl);
            i += (uint32_t)vl;
        }
    } else if (Qm == 4) {
        while (i < eqm) {
            size_t vl = __riscv_vsetvl_e8m2(eqm - i);
            vint8m2x4_t s = __riscv_vlseg4e8_v_i8m2x4(llr_in + 4u * i, vl);
            __riscv_vse8_v_i8m2(harq_e + 0u * eqm + i, __riscv_vget_v_i8m2x4_i8m2(s, 0), vl);
            __riscv_vse8_v_i8m2(harq_e + 1u * eqm + i, __riscv_vget_v_i8m2x4_i8m2(s, 1), vl);
            __riscv_vse8_v_i8m2(harq_e + 2u * eqm + i, __riscv_vget_v_i8m2x4_i8m2(s, 2), vl);
            __riscv_vse8_v_i8m2(harq_e + 3u * eqm + i, __riscv_vget_v_i8m2x4_i8m2(s, 3), vl);
            i += (uint32_t)vl;
        }
    } else if (Qm == 6) {
        while (i < eqm) {
            size_t vl = __riscv_vsetvl_e8m1(eqm - i);
            vint8m1x6_t s = __riscv_vlseg6e8_v_i8m1x6(llr_in + 6u * i, vl);
            __riscv_vse8_v_i8m1(harq_e + 0u * eqm + i, __riscv_vget_v_i8m1x6_i8m1(s, 0), vl);
            __riscv_vse8_v_i8m1(harq_e + 1u * eqm + i, __riscv_vget_v_i8m1x6_i8m1(s, 1), vl);
            __riscv_vse8_v_i8m1(harq_e + 2u * eqm + i, __riscv_vget_v_i8m1x6_i8m1(s, 2), vl);
            __riscv_vse8_v_i8m1(harq_e + 3u * eqm + i, __riscv_vget_v_i8m1x6_i8m1(s, 3), vl);
            __riscv_vse8_v_i8m1(harq_e + 4u * eqm + i, __riscv_vget_v_i8m1x6_i8m1(s, 4), vl);
            __riscv_vse8_v_i8m1(harq_e + 5u * eqm + i, __riscv_vget_v_i8m1x6_i8m1(s, 5), vl);
            i += (uint32_t)vl;
        }
    }

    /* HARQ combine */
    memcpy(harq_out, harq_prev, Ncb);
    uint32_t k = 0, ind = 0;
    while (k < E) {
        uint32_t span = (Ncb - ind < E - k) ? (Ncb - ind) : (E - k);
        vla_span_sadd_i8(harq_out + ind, harq_e + k, span);
        k += span;
        ind += span;
        if (ind == Ncb) ind = 0;
    }

    /* Sign-bit pack via vmslt + vsm + Zvbb vbrev8 */
    uint32_t p = 0;
    while (p < Ncb) {
        size_t vl = __riscv_vsetvl_e8m1(Ncb - p);
        /* Keep vl a multiple of 8 unless final tail */
        if (p + vl < Ncb && (vl & 7u) != 0u) vl &= ~7u;
        vint8m1_t v = __riscv_vle8_v_i8m1(harq_out + p, vl);
        vbool8_t neg = __riscv_vmslt_vx_i8m1_b8(v, 0, vl);
        uint8_t raw[16] __attribute__((aligned(16)));
        size_t nb = (vl + 7u) >> 3;
        __riscv_vsm_v_b8(raw, neg, vl);
        vuint8m1_t mb = __riscv_vbrev8_v_u8m1(__riscv_vle8_v_u8m1(raw, nb), nb);
        __riscv_vse8_v_u8m1(packed_bits + (p >> 3), mb, nb);
        p += (uint32_t)vl;
    }
    if ((Ncb & 7u) != 0u) {
        packed_bits[Ncb >> 3] &= (uint8_t)(0xFFu << (8u - (Ncb & 7u)));
    }
}

/* X100 RVV-256 (4x64b = 32B) Zvbc CRC-24A for cross-cluster Zvbc comparison! */
static inline uint32_t vla_barrett_64_to_24(uint64_t t, uint64_t mu64, uint64_t poly) {
    uint64_t t1 = t >> 24;
    uint64_t q_lo, q_hi, p_lo;
    __asm__("clmul %0, %1, %2" : "=r"(q_lo) : "r"(t1), "r"(mu64));
    __asm__("clmulh %0, %1, %2" : "=r"(q_hi) : "r"(t1), "r"(mu64));
    uint64_t q = (q_hi << 24) | (q_lo >> 40);
    __asm__("clmul %0, %1, %2" : "=r"(p_lo) : "r"(q), "r"(poly));
    return (uint32_t)((t ^ p_lo) & 0xFFFFFFULL);
}

static uint32_t d4_vla_zvbc_crc24a_32b(const d4_crc24a_consts_t *c, const uint8_t *data, size_t len) {
    /* 4-lane (256-bit) Zvbc folding: works identically on X100 (m1, vl=4) and A100 (vl=4)! */
    if (len < 32) {
        uint32_t crc = 0;
        for (size_t i = 0; i < len; i++) {
            crc = ((crc << 8) & 0xFFFFFFu) ^ c->lut[((crc >> 16) ^ data[i]) & 0xFFu];
        }
        return crc;
    }
    const size_t vl = 4;
    vuint64m1_t acc = __riscv_vrev8_v_u64m1(__riscv_vle64_v_u64m1((const uint64_t *)data, vl), vl);
    size_t pos = 32;
    uint64_t k256 = c->k256, k64 = c->k64;
    while (pos + 32 <= len) {
        vuint64m1_t blk = __riscv_vrev8_v_u64m1(__riscv_vle64_v_u64m1((const uint64_t *)(data + pos), vl), vl);
        vuint64m1_t lo  = __riscv_vclmul_vx_u64m1(acc, k256, vl);
        vuint64m1_t hi  = __riscv_vclmulh_vx_u64m1(acc, k256, vl);
        vuint64m1_t red = __riscv_vclmul_vx_u64m1(hi, k64, vl);
        acc = __riscv_vxor_vv_u64m1(blk, __riscv_vxor_vv_u64m1(lo, red, vl), vl);
        pos += 32;
    }
    vuint64m1_t vk = __riscv_vle64_v_u64m1(c->k_zbc4, vl);
    vuint64m1_t flo = __riscv_vclmul_vv_u64m1(acc, vk, vl);
    vuint64m1_t fhi = __riscv_vclmulh_vv_u64m1(acc, vk, vl);
    vuint64m1_t fred = __riscv_vxor_vv_u64m1(flo, __riscv_vclmul_vx_u64m1(fhi, k64, vl), vl);
    vuint64m1_t z0 = __riscv_vmv_v_x_u64m1(0, 1);
    uint64_t tot = __riscv_vmv_x_s_u64m1_u64(__riscv_vredxor_vs_u64m1_u64m1(fred, z0, vl));
    uint32_t crc = vla_barrett_64_to_24(tot, c->mu64, c->poly);
    while (pos < len) {
        crc = ((crc << 8) & 0xFFFFFFu) ^ c->lut[((crc >> 16) ^ data[pos++]) & 0xFFu];
    }
    return crc;
}

int d4_vla_fill_ops(d4_vec_ops_t *ops) {
    if (!ops) return -1;
    ops->rr_pack = d4_vla_rr_pack;
    ops->crc24a_128b = d4_vla_zvbc_crc24a_32b;
    ops->crc24a_256b = d4_vla_zvbc_crc24a_32b;
    return 0;
}
