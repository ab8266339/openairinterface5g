/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Experimental one-layer candidate. Inputs and outputs remain OAI c16/Q-format.
 * The caller has already applied cpe. The scaling avoids binary16 overflow.
 * Numerical equivalence to OAI integer arithmetic must be validated separately.
 */
#include <immintrin.h>
#include <math.h>
static inline __m256i r261_fp16_conj_mul(__m256i h, __m256i x, unsigned shift)
{
  const __m256h scale = _mm256_set1_ph((_Float16)(1.0f / 1024.0f));
  const __m256h hh = _mm256_mul_ph(_mm256_cvtepi16_ph(h), scale);
  const __m256h xh = _mm256_mul_ph(_mm256_cvtepi16_ph(x), scale);
  const __m256h sum = _mm256_fcmul_pch(xh, hh);
  __m512 out = _mm512_mul_ps(_mm512_cvtph_ps((__m256i)sum), _mm512_set1_ps(ldexpf(1.0f, 20-(int)shift)));
  out = _mm512_max_ps(_mm512_set1_ps(-32768.0f), _mm512_min_ps(_mm512_set1_ps(32767.0f), out));
  return _mm512_cvtsepi32_epi16(_mm512_cvttps_epi32(_mm512_floor_ps(out)));
}
