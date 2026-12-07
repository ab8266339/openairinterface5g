/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F64_D5_LDPC_ABI_H
#define F64_D5_LDPC_ABI_H

#include <stdint.h>
#include <stddef.h>

#define D5_BG1_ROWS    46
#define D5_BG1_COLS    68
#define D5_BG1_KB      22
#define D5_BG1_EDGES   316
#define D5_BG1_MAX_DEG 19
#define D5_MAX_TILES   3
#define D5_SENT_I16    8
#define D5_SENT_I8     16

#define D5_LSTRIDE(ztot) (2 * (ztot) + D5_SENT_I16)
#define D5_RSTRIDE(ztot) ((ztot) + D5_SENT_I8)

typedef struct {
    int32_t l_off_tile;
    int32_t r_off_tile;
    int16_t wrap_mode;
    int16_t nlo;
} d5_tile_desc_t;

typedef struct {
    int32_t l_off_s;
    int32_t r_off;
    uint16_t shift;
    uint16_t col;
    d5_tile_desc_t tile[D5_MAX_TILES];
} d5_edge_desc_t;

typedef struct {
    uint16_t edge0;
    uint8_t  deg;
    uint8_t  pad;
    d5_edge_desc_t e[D5_BG1_MAX_DEG];
} d5_row_desc_t;

/*
 * Unified BG1 Plan:
 * - For standard 1-CB mode: z_base = Z, k_pack = 1, z_tot = Z.
 * - For Sub-Tile Multi-CB mode:
 *     * Z=32, k_pack=4 -> z_tot = 128 (ntiles=1, vl[0]=128, shift_eff = (shift % 32) * 4)
 *     * Z=64, k_pack=2 -> z_tot = 128 (ntiles=1, vl[0]=128, shift_eff = (shift % 64) * 2)
 */
typedef struct {
    int z_base;
    int k_pack;
    int z_tot;
    int lstride;
    int rstride;
    int ntiles;
    int z0[D5_MAX_TILES];
    int vl[D5_MAX_TILES];
    d5_row_desc_t row[D5_BG1_ROWS];
} d5_ldpc_plan_t;

typedef struct {
    int z_tot;
    int lstride;
    int rstride;
    int16_t *L; /* [68 * lstride] */
    int8_t  *R; /* [316 * rstride] */
} d5_ldpc_work_t;

/* Minimum workspace bytes needed in TCM or DRAM (128-byte aligned sections) */
static inline size_t d5_work_bytes(int z_tot) {
    size_t lb = ((size_t)D5_BG1_COLS * (size_t)D5_LSTRIDE(z_tot) * sizeof(int16_t) + 127u) & ~127u;
    size_t rb = ((size_t)D5_BG1_EDGES * (size_t)D5_RSTRIDE(z_tot) * sizeof(int8_t) + 127u) & ~127u;
    return 128u + lb + 128u + rb + 128u;
}

static inline void d5_bind_work_mem(d5_ldpc_work_t *w, int z_tot, uint8_t *mem) {
    size_t lb = ((size_t)D5_BG1_COLS * (size_t)D5_LSTRIDE(z_tot) * sizeof(int16_t) + 127u) & ~127u;
    w->z_tot   = z_tot;
    w->lstride = D5_LSTRIDE(z_tot);
    w->rstride = D5_RSTRIDE(z_tot);
    w->L       = (int16_t *)(mem + 128u);
    w->R       = (int8_t *)(mem + 128u + lb + 128u);
}

int d5_ldpc_plan_init(d5_ldpc_plan_t *fp, int z_base, int k_pack);

/* Scalar decoder & hard-bit extractors */
int d5_scalar_decode_1cb(const d5_ldpc_plan_t *fp, d5_ldpc_work_t *w,
                         const int8_t *llr_68z, int iters, uint8_t *packed_22z_bytes);

void d5_extract_hard_code_1cb(const d5_ldpc_plan_t *fp, const d5_ldpc_work_t *w,
                              uint8_t *msg_bits_22z, uint8_t *code_bits_68z);

void d5_extract_hard_code_kpack(const d5_ldpc_plan_t *fp, const d5_ldpc_work_t *w,
                                int cb_idx, uint8_t *msg_bits_22z, uint8_t *code_bits_68z);

typedef struct {
    int (*decode_1cb)(const d5_ldpc_plan_t *fp, d5_ldpc_work_t *w,
                      const int8_t *llr_68z, int iters, uint8_t *packed_22z_bytes);
    int (*decode_kpack)(const d5_ldpc_plan_t *fp, d5_ldpc_work_t *w,
                        const int8_t *const *llr_cbs, int iters, uint8_t *const *packed_cbs);
} d5_ldpc_ops_t;

#endif /* F64_D5_LDPC_ABI_H */
