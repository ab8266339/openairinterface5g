/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * T4a: CRC24A/B/C and CRC16 for SpacemiT K3, scalar Zbc (clmul/clmulh).
 *
 * Written 2026-11-14 on HXTJThinkPad. Not compiled and not run on this machine.
 * The self-test on k3 is the first execution.
 *
 * Semantics match openair1/PHY/CODING/crc_byte.c (OAI develop dfb296a):
 * MSB first, init 0, no final XOR. The w-bit CRC sits in the high bits of
 * the uint32 (CRC-24 in bits [31:8], CRC-16 in bits [31:16]). That is the
 * same integer as (M(x) * x^32) mod P(x), where P(x) = x^32 + pi(x) and pi
 * is the polynomial constant already stored in crc_byte.c.
 *
 * x^32 ≡ pi (mod P), so a 64-bit block U updates the register by
 * (U * pi) mod P. U is built in big-endian bit order: bit 63 of U is the
 * first message bit of the block. See NOTES.md for the algebra and the
 * hand check on a degree-3 toy polynomial.
 *
 * Folding constants are not pasted as unexplained literals. pi is copied
 * from crc_byte.c (line numbers below). k64 = x^64 mod P and mu0 = the low
 * 32 bits of floor(x^64 / P) are computed by k3_crc_clmul_init() with a
 * shift register and checked against an independent long division. For
 * CRC-24A/B the self-test also compares them to k3 and q in the pclmul
 * contexts (crc_byte.c lines 83-84 and 155-156). k1/k2 of those contexts
 * are the 128-bit Intel fold constants and are not used here.
 *
 * The functions are compiled for rv64gc_zba_zbb_zbc_zbs even if the
 * translation unit's -march includes V, so this file does not emit RVV.
 */
#ifndef K3_CRC_CLMUL_RV_H
#define K3_CRC_CLMUL_RV_H

#include <stdint.h>

/* Same arch string on every function in this header. always_inline helpers
 * must match their caller or GCC rejects the inline. noinline entry points
 * stay out of a translation unit that was compiled with V. */
#define K3_CRC_ARCH __attribute__((target("arch=rv64gc_zba_zbb_zbc_zbs")))
#define K3_CRC_FN K3_CRC_ARCH __attribute__((noinline))

/* crc_byte.c lines 23, 26, 28, 31. */
#define K3_CRC_PI_24A 0x864cfb00u
#define K3_CRC_PI_24B 0x80006300u
#define K3_CRC_PI_24C 0xb2b11700u
#define K3_CRC_PI_16  0x10210000u

enum {
  K3_F_24A = 0,
  K3_F_24B = 1,
  K3_F_24C = 2,
  K3_F_16 = 3,
  K3_F_N = 4
};

typedef struct {
  uint32_t pi;
  uint32_t k64;       /* x^64 mod P, from long division */
  uint32_t k64_shift; /* same value from the shift register; must match k64 */
  uint32_t mu0;       /* low 32 bits of floor(x^64 / P) */
  uint32_t quot_hi;   /* bit 32 of that quotient; must be 1 */
  int methods_agree;
  int identity_ok;    /* (x^32+mu0)*(x^32+pi) + k64 == x^64, checked with clmul */
  uint32_t tab[256];  /* crcbit() of one byte; same construction as crcTableInit */
} k3_crc_fold_t;

/* 8-byte blocks redone with the byte table because Barrett's high half did
 * not cancel. The self-test reads this and FAILs if it is nonzero.
 * unused: the OAI translation unit only writes it. */
static uint64_t k3_crc_barrett_fallback_blocks __attribute__((unused));
static volatile int k3_crc_fold_ready;
static k3_crc_fold_t k3_crc_folds_store[K3_F_N];

static inline K3_CRC_ARCH __attribute__((always_inline)) uint64_t k3_clmul(uint64_t a, uint64_t b)
{
  uint64_t r;
  __asm__("clmul %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

static inline K3_CRC_ARCH __attribute__((always_inline)) uint64_t k3_clmulh(uint64_t a, uint64_t b)
{
  uint64_t r;
  __asm__("clmulh %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

/* Same 8 steps as crcbit() in crc_byte.c lines 46-63. */
static K3_CRC_ARCH uint32_t k3_crc_lfsr_byte(uint32_t crc, uint32_t poly, uint8_t byte)
{
  uint32_t c = ((uint32_t)byte) << 24;
  int i;

  for (i = 8; i != 0; i--) {
    if ((1u << 31) & (c ^ crc))
      crc = (crc << 1) ^ poly;
    else
      crc <<= 1;
    c <<= 1;
  }
  return crc;
}

/* floor(x^n / P) and x^n mod P, P = x^32 + pi. Only n = 64 is used. */
static K3_CRC_ARCH void k3_crc_div_xpow(uint32_t pi, int n, uint32_t *rem, uint32_t *mu0, uint32_t *qhi)
{
  uint64_t P = (1ULL << 32) | (uint64_t)pi;
  uint64_t r = 0;
  uint64_t q = 0;
  int deg;

  for (deg = n; deg >= 0; deg--) {
    r = (r << 1) | (uint64_t)(deg == n);
    q <<= 1;
    if (r & (1ULL << 32)) {
      r ^= P;
      q |= 1ULL;
    }
  }
  *rem = (uint32_t)r;
  *mu0 = (uint32_t)q;
  *qhi = (uint32_t)(q >> 32);
}

static K3_CRC_ARCH uint32_t k3_crc_xpow_shift(uint32_t pi, int n)
{
  uint32_t r = 1u;
  int i;

  for (i = 0; i < n; i++) {
    uint32_t msb = r >> 31;
    r <<= 1;
    if (msb)
      r ^= pi;
  }
  return r;
}

K3_CRC_FN
static void k3_crc_clmul_init(void)
{
  static const uint32_t pis[K3_F_N] = {
    K3_CRC_PI_24A, K3_CRC_PI_24B, K3_CRC_PI_24C, K3_CRC_PI_16
  };
  int id;

  if (k3_crc_fold_ready)
    return;

  for (id = 0; id < K3_F_N; id++) {
    k3_crc_fold_t *f = &k3_crc_folds_store[id];
    int c;
    uint64_t ident;

    f->pi = pis[id];
    k3_crc_div_xpow(f->pi, 64, &f->k64, &f->mu0, &f->quot_hi);
    f->k64_shift = k3_crc_xpow_shift(f->pi, 64);
    f->methods_agree = (f->k64 == f->k64_shift);
    /* (mu0 + pi) * x^32 + (mu0 * pi) + k64 == 0, see NOTES.md. */
    ident = ((uint64_t)(f->mu0 ^ f->pi) << 32) ^ k3_clmul(f->mu0, f->pi) ^ (uint64_t)f->k64;
    f->identity_ok = (ident == 0 && f->quot_hi == 1 && f->methods_agree);
    for (c = 0; c < 256; c++)
      f->tab[c] = k3_crc_lfsr_byte(0, f->pi, (uint8_t)c);
  }

  __asm__ __volatile__("fence w,w" ::: "memory");
  k3_crc_fold_ready = 1;
}

static K3_CRC_ARCH __attribute__((unused)) const k3_crc_fold_t *k3_crc_folds(void)
{
  if (!k3_crc_fold_ready)
    k3_crc_clmul_init();
  return k3_crc_folds_store;
}

K3_CRC_FN
static uint32_t k3_crc_clmul_run(unsigned char *inptr, int bitlen, int id)
{
  const k3_crc_fold_t *f;
  const uint8_t *in;
  const uint32_t *tab;
  int nbytes, resbit, i;
  uint32_t crc;

  if (bitlen <= 0)
    return 0;
  if (!k3_crc_fold_ready)
    k3_crc_clmul_init();

  f = &k3_crc_folds_store[id];
  in = (const uint8_t *)inptr;
  tab = f->tab;
  nbytes = bitlen / 8;
  resbit = bitlen % 8;
  crc = 0;
  i = 0;

  while (i + 8 <= nbytes) {
    uint64_t D = 0;
    uint64_t U, lo, hi, S, prod_mu, prod_p, rem_full;
    uint32_t A1, A0, q;
    int b;

    for (b = 0; b < 8; b++)
      D = (D << 8) | in[i + b];
    /* Prefix remainder occupies the high half of the next 64 message bits. */
    U = D ^ ((uint64_t)crc << 32);
    lo = k3_clmul(U, f->pi);
    hi = k3_clmulh(U, f->pi);
    /* hi * x^64 ≡ hi * k64 (mod P); lo is the low 64 bits of U*pi. */
    S = lo ^ k3_clmul(hi, f->k64);

    A1 = (uint32_t)(S >> 32);
    A0 = (uint32_t)S;
    prod_mu = k3_clmul(A1, f->mu0);
    q = A1 ^ (uint32_t)(prod_mu >> 32);
    prod_p = k3_clmul(q, f->pi);
    rem_full = (uint64_t)A0 ^ prod_p ^ (prod_mu & 0xFFFFFFFF00000000ULL);
    if ((rem_full >> 32) != 0) {
      /* Do not return a low half we could not prove reduced. Redo this
       * block with the same byte update as crc_byte.c. */
      k3_crc_barrett_fallback_blocks++;
      for (b = 0; b < 8; b++)
        crc = (crc << 8) ^ tab[in[i + b] ^ (uint8_t)(crc >> 24)];
    } else {
      crc = (uint32_t)rem_full;
    }
    i += 8;
  }

  for (; i < nbytes; i++)
    crc = (crc << 8) ^ tab[in[i] ^ (uint8_t)(crc >> 24)];

  if (resbit > 0) {
    /* crc_byte.c lines 139, 175, 199, 218. resbit is 1..7, never 32. */
    uint32_t idx = ((uint32_t)in[nbytes] >> (8 - resbit)) ^ (crc >> (32 - resbit));
    crc = (crc << resbit) ^ tab[idx & 0xffu];
  }
  return crc;
}

K3_CRC_FN
static uint32_t crc24a_clmul(unsigned char *inptr, int bitlen)
{
  return k3_crc_clmul_run(inptr, bitlen, K3_F_24A);
}

K3_CRC_FN
static uint32_t crc24b_clmul(unsigned char *inptr, int bitlen)
{
  return k3_crc_clmul_run(inptr, bitlen, K3_F_24B);
}

K3_CRC_FN
static uint32_t crc24c_clmul(unsigned char *inptr, int bitlen)
{
  return k3_crc_clmul_run(inptr, bitlen, K3_F_24C);
}

K3_CRC_FN
static uint32_t crc16_clmul(unsigned char *inptr, int bitlen)
{
  return k3_crc_clmul_run(inptr, bitlen, K3_F_16);
}

#endif /* K3_CRC_CLMUL_RV_H */