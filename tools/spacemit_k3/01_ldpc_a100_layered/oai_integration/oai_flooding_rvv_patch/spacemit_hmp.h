/*
 * SpacemiT K3 HMP helpers — bind LDPC / PHY workers to A100 (VLEN=1024).
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */
#ifndef SPACEMIT_HMP_H
#define SPACEMIT_HMP_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** True if /proc/set_ai_thread exists (SpacemiT HMP kernel). */
bool spacemit_hmp_available(void);

/**
 * Mark current thread as AI thread and restrict affinity to A100 (cpu8-15).
 * Must be called before the process/thread runs RVV if migrating from X100.
 * @return 0 on success, -1 on failure (errno set).
 */
int spacemit_hmp_bind_ai_thread(void);

/** Current hardware VLEN in bits (via CSR vlenb), or 0 if unavailable. */
uint64_t spacemit_rvv_vlen_bits(void);

/** True if current affinity is entirely within cpu8-15. */
bool spacemit_on_a100(void);

#ifdef __cplusplus
}
#endif
#endif
