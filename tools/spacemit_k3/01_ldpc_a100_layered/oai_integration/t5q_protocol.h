/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef T5Q_PROTOCOL_H
#define T5Q_PROTOCOL_H
/*
 * T5Q_PROTOCOL_V3 replaces V2 before any AWGN observation.
 * V1 attached rem(a(x), g) and treated every Z x C pair as a standard TB.
 * V2 augmented the CRC but still labelled non-TBS points standard_tb and
 * quantized floor(16*y/sigma). A V1 or V2 corpus is not a V3 corpus.
 */
#define T5Q_PROTOCOL "T5Q_PROTOCOL_V3"
#define T5Q_PROTOCOL_V1_INVALID "T5Q_PROTOCOL_V1"
#define T5Q_PROTOCOL_V2_INVALID "T5Q_PROTOCOL_V2"

#include <stdint.h>

enum {
  T5Q_COL = 68,
  T5Q_ROW = 46,
  T5Q_EDGES = 316,
  T5Q_MAX_DEG = 19,
  T5Q_KB = 22,
  T5Q_Z_MAX = 384,
  T5Q_SENT_I16 = 8,
  T5Q_SENT_I8 = 16,
  T5Q_PUNCTURE_COLS = 2,
  T5Q_SNR_N = 7,
  T5Q_TRIALS_EXPLORATORY = 20,
  T5Q_MATCH_TRIALS = 4,
  T5Q_PILOT_TRIALS = 4,
  T5Q_PILOT_SNR_X10 = 15,
  T5Q_TRIALS_PUBLICATION = 1000,
  T5Q_EQUIV_MIN_TRIALS = 1000,
  T5Q_EQUIV_CLAIM = 0,
  T5Q_ITERS_QUALITY = 5,
  T5Q_ITERS_NOISELESS = 10,
  T5Q_ITERS_ET_MAX = 10,
  T5Q_LLR_MAG = 127,
  T5Q_KCB_BG1 = 8448,
  T5Q_CB_CRC_LEN = 24,
  T5Q_GEOM_STANDARD_TB = 1,
  T5Q_GEOM_SYNTHETIC_CB_BATCH = 2,
  T5Q_GEOM_SEG_CANDIDATE = 3
};

/* CRC-24 polynomials without the x^24 term. TS 38.212 5.1. */
#define T5Q_CRC24A 0x864CFBu
#define T5Q_CRC24B 0x800063u

/*
 * rem(x^24, g) equals the low 24 bits of g. That is the NR CRC of payload bit 1.
 * The 25-ones constants are unaugmented V1 remainders, not NR attachment values.
 */
#define T5Q_KAT24A_BIT1 0x864CFBu
#define T5Q_KAT24B_BIT1 0x800063u
#define T5Q_V1_RAW24A_25ONES 0x79B304u
#define T5Q_V1_RAW24B_25ONES 0x7FFF9Cu

#define T5Q_PAYLOAD_SEED 0x71500001ull
#define T5Q_NOISE_SEED 0xA6E00001ull

/* Es/N0 grid in tenths of a dB. Indices 0, 3 and 6 are the exploratory match subset. */
static const int T5Q_SNR_X10[T5Q_SNR_N] = {-20, 0, 10, 20, 30, 40, 60};

/* BG1 lifting sizes, TS 38.212 Table 5.3.2-1. Minimum Z is the smallest entry with 22*Z >= K'. */
static const int T5Q_BG1_Z[] = {2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,
                                 15,  16,  18,  20,  22,  24,  26,  28,  30,  32,  36,  40,  44,
                                 48,  52,  56,  60,  64,  72,  80,  88,  96,  104, 112, 120, 128,
                                 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384};

typedef struct t5q_case_spec {
  int id;
  int z;
  int ils;
  int k_prime;
  int c_blocks;
  int geom_class;
  const char *tag;
} t5q_case_spec;

/*
 * Ids 1-9 keep the requested Z x C stress grid. Ids 10-12 keep the extra
 * arbitrary or candidate points from V2. None of 1-12 is a frozen 38.214 TBS.
 * Ids 13-18 are a separate byte-aligned BG1 inventory at Z=288/352/384.
 * The tag is a name. geom_class is the only geometry label.
 *
 * Standard rows are the R>1/4 branch of dfb296a nr_compute_tbs, with
 * Ninfo = Np+24 and Np an exact multiple of 2^n so ROUNDIDIV does not
 * depend on a tie. n = floor(log2(Np))-5 stays inside the bin, away from
 * both powers of two. Segmentation then matches get_C, and get_Zout matches
 * the 38.212 minimum Z. The K3 inventory program has to reproduce these rows
 * after the live source hash check. This header does not enumerate Ninfo.
 */
static const t5q_case_spec T5Q_CASES[] = {
    {1, 288, 4, 6200, 3, T5Q_GEOM_SEG_CANDIDATE, "Z288C3"},
    {2, 288, 4, 6200, 5, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z288C5"},
    {3, 288, 4, 6200, 12, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z288C12"},
    {4, 352, 5, 7600, 3, T5Q_GEOM_SEG_CANDIDATE, "Z352C3"},
    {5, 352, 5, 7600, 5, T5Q_GEOM_SEG_CANDIDATE, "Z352C5"},
    {6, 352, 5, 7600, 12, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z352C12"},
    {7, 384, 1, 8300, 3, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z384C3"},
    {8, 384, 1, 8300, 5, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z384C5"},
    {9, 384, 1, 8300, 12, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z384C12"},
    {10, 288, 4, 6200, 2, T5Q_GEOM_SEG_CANDIDATE, "Z288C2"},
    {11, 384, 1, 8300, 4, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z384C4"},
    {12, 384, 1, 8300, 1, T5Q_GEOM_SYNTHETIC_CB_BATCH, "Z384C1"},
    {13, 384, 1, 7960, 1, T5Q_GEOM_STANDARD_TB, "STD384C1"},
    {14, 352, 5, 7704, 1, T5Q_GEOM_STANDARD_TB, "STD352C1"},
    {15, 288, 4, 6168, 1, T5Q_GEOM_STANDARD_TB, "STD288C1"},
    {16, 384, 1, 7976, 2, T5Q_GEOM_STANDARD_TB, "STD384C2"},
    {17, 352, 5, 7208, 2, T5Q_GEOM_STANDARD_TB, "STD352C2"},
    {18, 288, 4, 5672, 2, T5Q_GEOM_STANDARD_TB, "STD288C2"}};

static inline int t5q_case_count(void) {
  return (int)(sizeof T5Q_CASES / sizeof T5Q_CASES[0]);
}

static inline int t5q_bg1_z_count(void) {
  return (int)(sizeof T5Q_BG1_Z / sizeof T5Q_BG1_Z[0]);
}

static inline const t5q_case_spec *t5q_case_by_id(int id) {
  int i;
  for (i = 0; i < t5q_case_count(); i++) {
    if (T5Q_CASES[i].id == id)
      return &T5Q_CASES[i];
  }
  return 0;
}

static inline int t5q_cb_crc_bits(const t5q_case_spec *c) {
  return c->c_blocks > 1 ? T5Q_CB_CRC_LEN : 0;
}

static inline int t5q_e_bits(const t5q_case_spec *c) {
  return 2 * (c->k_prime - 24);
}

/* A is TB information bits. C=1 has no CB CRC, so A = K'-24. C>1 uses A = C*(K'-24)-24. */
static inline int t5q_a_bits(const t5q_case_spec *c) {
  if (c->c_blocks <= 1)
    return c->k_prime - 24;
  return c->c_blocks * (c->k_prime - 24) - 24;
}

static inline int t5q_b_bits(const t5q_case_spec *c) { return t5q_a_bits(c) + 24; }

static inline int t5q_k_bits(const t5q_case_spec *c) { return T5Q_KB * c->z; }

static inline int t5q_f_bits(const t5q_case_spec *c) {
  return t5q_k_bits(c) - c->k_prime;
}

static inline int t5q_ils_of_z(int z) {
  if (z == 224)
    return 3;
  if (z == 288)
    return 4;
  if (z == 352)
    return 5;
  if (z == 384)
    return 1;
  return -1;
}

static inline int t5q_snr_is_match(int snr_index) {
  return snr_index == 0 || snr_index == 3 || snr_index == 6;
}

static inline int t5q_iters_ok(int iters) {
  return iters == 1 || iters == 2 || iters == 5 || iters == 10;
}

static inline const char *t5q_geom_class_name(int geom_class) {
  if (geom_class == T5Q_GEOM_STANDARD_TB)
    return "standard_tb";
  if (geom_class == T5Q_GEOM_SYNTHETIC_CB_BATCH)
    return "synthetic_cb_batch";
  if (geom_class == T5Q_GEOM_SEG_CANDIDATE)
    return "seg_byte_candidate";
  return "invalid";
}

#endif
