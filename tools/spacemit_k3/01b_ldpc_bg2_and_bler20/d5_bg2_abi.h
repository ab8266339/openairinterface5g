/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F65_D5_BG2_ABI_H
#define F65_D5_BG2_ABI_H

#include <stdint.h>
#include <stddef.h>

#define D5_BG2_ROWS    42
#define D5_BG2_COLS    52
#define D5_BG2_KB      10
#define D5_BG2_EDGES   197
#define D5_BG2_MAX_DEG 10
#define D5_BG2_TILES   3
#define D5_BG2_SENT16  8
#define D5_BG2_SENT8   16
#define D5_BG2_MAX_IT  20

#define D5_BG2_LSTRIDE(ztot) (2 * (ztot) + D5_BG2_SENT16)
#define D5_BG2_RSTRIDE(ztot) ((ztot) + D5_BG2_SENT8)

typedef struct {
    int32_t l_off_tile;
    int32_t r_off_tile;
    int16_t wrap_mode;
    int16_t nlo;
} d5_bg2_tile_t;

typedef struct {
    int32_t l_off_s;
    int32_t r_off;
    uint16_t shift;
    uint16_t col;
    d5_bg2_tile_t tile[D5_BG2_TILES];
} d5_bg2_edge_t;

typedef struct {
    uint16_t edge0;
    uint8_t  deg;
    uint8_t  pad;
    d5_bg2_edge_t e[D5_BG2_MAX_DEG];
} d5_bg2_row_t;

/*
 * Unified 3GPP TS 38.212 BG2 (42x52, 197 edges, max deg 10) plan:
 * - 1-CB mode: z_base in all 51 3GPP Z values (2..384), k_pack = 1, z_tot = z_base.
 * - Multi-CB sub-tile packing (A100 VLEN=1024):
 *     * Z=32, k_pack=4 -> z_tot = 128 (4 CBs/register, shift_eff = (shift % 32) * 4)
 *     * Z=64, k_pack=2 -> z_tot = 128 (2 CBs/register, shift_eff = (shift % 64) * 2)
 */
typedef struct {
    int z_base;
    int k_pack;
    int z_tot;
    int lstride;
    int rstride;
    int ntiles;
    int z0[D5_BG2_TILES];
    int vl[D5_BG2_TILES];
    d5_bg2_row_t row[D5_BG2_ROWS];
} d5_bg2_plan_t;

typedef struct {
    int z_tot;
    int lstride;
    int rstride;
    int16_t *L; /* [52 * lstride] */
    int8_t  *R; /* [197 * rstride] */
} d5_bg2_work_t;

static inline size_t d5_bg2_work_bytes(int z_tot) {
    size_t lb = ((size_t)D5_BG2_COLS * (size_t)D5_BG2_LSTRIDE(z_tot) * sizeof(int16_t) + 127u) & ~127u;
    size_t rb = ((size_t)D5_BG2_EDGES * (size_t)D5_BG2_RSTRIDE(z_tot) * sizeof(int8_t) + 127u) & ~127u;
    return 128u + lb + 128u + rb + 128u;
}

static inline void d5_bg2_bind_work_mem(d5_bg2_work_t *w, int z_tot, uint8_t *mem) {
    size_t lb = ((size_t)D5_BG2_COLS * (size_t)D5_BG2_LSTRIDE(z_tot) * sizeof(int16_t) + 127u) & ~127u;
    w->z_tot   = z_tot;
    w->lstride = D5_BG2_LSTRIDE(z_tot);
    w->rstride = D5_BG2_RSTRIDE(z_tot);
    w->L       = (int16_t *)(mem + 128u);
    w->R       = (int8_t *)(mem + 128u + lb + 128u);
}

int d5_bg2_plan_init(d5_bg2_plan_t *fp, int z_base, int k_pack);
void d5_bg2_work_poison(d5_bg2_work_t *w);
int d5_bg2_work_sentinels_ok(const d5_bg2_work_t *w);
int d5_bg2_work_mirrors_ok(const d5_bg2_work_t *w);

int d5_bg2_scalar_syndrome_ok(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w);
int d5_bg2_scalar_decode_1cb(const d5_bg2_plan_t *fp, d5_bg2_work_t *w,
                             const int8_t *llr_52z, int max_iters, int early_stop,
                             uint8_t *packed_10z_bytes, int *iters_used_out);

void d5_bg2_extract_hard_1cb(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w,
                             uint8_t *msg_bits_10z, uint8_t *code_bits_52z);
void d5_bg2_extract_hard_kpack(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w,
                               int cb_idx, uint8_t *msg_bits_10z, uint8_t *code_bits_52z);

typedef struct {
    int (*decode_1cb)(const d5_bg2_plan_t *fp, d5_bg2_work_t *w,
                      const int8_t *llr_52z, int max_iters, int early_stop,
                      uint8_t *packed_10z_bytes, int *iters_used_out);
    int (*decode_kpack)(const d5_bg2_plan_t *fp, d5_bg2_work_t *w,
                        const int8_t *const *llr_cbs, int max_iters, int early_stop,
                        uint8_t *const *packed_cbs, int *iters_used_out);
    int (*syndrome_ok)(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w);
} d5_bg2_ops_t;

#endif /* F65_D5_BG2_ABI_H */
