/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * F64 Unified Cross-ISA O-RAN Baseband Benchmark Common Header
 * Deterministic splitmix64 PRNG, 3GPP CRC-24A, timing/statistics utilities,
 * and inclusion of exact 3GPP TS 38.212 BG1 tables + systematic encoder/syndrome verifier.
 */
#ifndef F64_COMMON_ORAN_VEC_H
#define F64_COMMON_ORAN_VEC_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "f64_3gpp_bg_tables.h"

#define F64_SEED_BASE 0x20261118ULL

static inline uint64_t f64_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double f64_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int f64_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    double min_us;
    double p50_us;
    double mean_us;
    double p95_us;
    double p99_us;
    double p999_us;
} f64_stats_t;

static inline f64_stats_t f64_compute_stats(double *samples, int n) {
    f64_stats_t s = {0, 0, 0, 0, 0, 0};
    if (n <= 0) return s;
    qsort(samples, (size_t)n, sizeof(double), f64_cmp_double);
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += samples[i];
    int idx50 = (n - 1) / 2;
    int idx95 = (int)ceil(0.95 * n) - 1;
    int idx99 = (int)ceil(0.99 * n) - 1;
    int idx999 = (int)ceil(0.999 * n) - 1;
    if (idx95 < 0) idx95 = 0;
    if (idx95 >= n) idx95 = n - 1;
    if (idx99 < 0) idx99 = 0;
    if (idx99 >= n) idx99 = n - 1;
    if (idx999 < 0) idx999 = 0;
    if (idx999 >= n) idx999 = n - 1;
    s.min_us = samples[0];
    s.p50_us = samples[idx50];
    s.mean_us = sum / (double)n;
    s.p95_us = samples[idx95];
    s.p99_us = samples[idx99];
    s.p999_us = samples[idx999];
    return s;
}

static inline void f64_gen_iq16(int16_t *buf, size_t n_complex, uint64_t seed, int16_t amp) {
    uint64_t st = seed;
    for (size_t i = 0; i < 2 * n_complex; i++) {
        int32_t v = (int32_t)(f64_splitmix64(&st) % (uint64_t)(2 * amp + 1)) - amp;
        buf[i] = (int16_t)v;
    }
}

/* Generate encoded codeword + noisy LLR vector (c=0 -> +mag, c=1 -> -mag, ~2.5% flipped bits) */
static inline void f64_gen_bg1_test_cb(int z, uint64_t seed, uint8_t *msg_22z, uint8_t *code_68z, int8_t *llr_68z) {
    uint64_t st = seed;
    for (int i = 0; i < 22 * z; i++) {
        msg_22z[i] = (uint8_t)(f64_splitmix64(&st) & 1ULL);
    }
    f64_bg1_encode_bits(z, msg_22z, code_68z);
    for (int i = 0; i < 68 * z; i++) {
        int mag = 16 + (int)(f64_splitmix64(&st) & 15ULL); /* [16, 31] */
        int flip = ((f64_splitmix64(&st) & 63ULL) == 0) ? -1 : 1; /* ~1.56% channel bit errors */
        int sign = (code_68z[i] ? -1 : 1) * flip;
        if (flip < 0) mag = 4 + (int)(f64_splitmix64(&st) & 3ULL); /* realistic weak flipped LLR */
        /* 3GPP puncturing of first 2*Z systematic columns: LLR = 0! */
        if (i < 2 * z) {
            llr_68z[i] = 0;
        } else {
            llr_68z[i] = (int8_t)(sign * mag);
        }
    }
}

/* 3GPP CRC-24A generator polynomial: 0x1864CFB (width 24, init 0) */
#define F64_CRC24A_POLY 0x1864CFBUL

static inline uint32_t f64_crc24a_ref_bitwise(const uint8_t *data, size_t len) {
    uint32_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= ((uint32_t)data[i]) << 16;
        for (int b = 0; b < 8; b++) {
            crc <<= 1;
            if (crc & 0x1000000UL) crc ^= F64_CRC24A_POLY;
        }
    }
    return crc & 0xFFFFFFUL;
}

#endif /* F64_COMMON_ORAN_VEC_H */
