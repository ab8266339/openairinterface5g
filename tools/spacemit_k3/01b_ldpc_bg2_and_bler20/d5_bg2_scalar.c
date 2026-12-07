/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "d5_bg2_scalar.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include "d5_bg2_abi.h"
#include "f64_3gpp_bg2_tables.h"
#include <string.h>

static int bg2_fill_tiles(int z_tot, int *ntiles, int z0[D5_BG2_TILES], int vl[D5_BG2_TILES]) {
    memset(z0, 0, sizeof(int) * D5_BG2_TILES);
    memset(vl, 0, sizeof(int) * D5_BG2_TILES);
    if (z_tot <= 128) {
        *ntiles = 1;
        z0[0] = 0; vl[0] = z_tot;
    } else if (z_tot <= 256) {
        *ntiles = 2;
        z0[0] = 0;   vl[0] = 128;
        z0[1] = 128; vl[1] = z_tot - 128;
    } else if (z_tot <= 384) {
        *ntiles = 3;
        z0[0] = 0;   vl[0] = 128;
        z0[1] = 128; vl[1] = 128;
        z0[2] = 256; vl[2] = z_tot - 256;
    } else {
        return -1;
    }
    return 0;
}

int d5_bg2_plan_init(d5_bg2_plan_t *fp, int z_base, int k_pack) {
    if (!fp || z_base <= 0 || (k_pack != 1 && k_pack != 2 && k_pack != 4)) return -1;
    int ils = f64_bg2_ils_for_z(z_base);
    if (ils < 0) return -1;
    int z_tot = z_base * k_pack;
    if (k_pack > 1 && z_tot != 128) return -1;

    memset(fp, 0, sizeof(*fp));
    fp->z_base  = z_base;
    fp->k_pack  = k_pack;
    fp->z_tot   = z_tot;
    fp->lstride = D5_BG2_LSTRIDE(z_tot);
    fp->rstride = D5_BG2_RSTRIDE(z_tot);
    if (bg2_fill_tiles(z_tot, &fp->ntiles, fp->z0, fp->vl) != 0) return -1;

    int edge_id = 0;
    for (int r = 0; r < D5_BG2_ROWS; r++) {
        int e_beg = (int)f64_bg2_row_ptr[r];
        int e_end = (int)f64_bg2_row_ptr[r + 1];
        int deg = e_end - e_beg;
        d5_bg2_row_t *row = &fp->row[r];
        row->edge0 = (uint16_t)edge_id;
        row->deg   = (uint8_t)deg;

        for (int j = 0; j < deg; j++) {
            int col    = (int)f64_bg2_col_idx[e_beg + j];
            int sh_b   = (int)(f64_bg2_shifts[ils][e_beg + j] % (uint16_t)z_base);
            int sh_eff = sh_b * k_pack;
            int base   = col * fp->lstride;

            d5_bg2_edge_t *ed = &row->e[j];
            ed->col     = (uint16_t)col;
            ed->shift   = (uint16_t)sh_eff;
            ed->l_off_s = (int32_t)(base + sh_eff);
            ed->r_off   = (int32_t)(edge_id * fp->rstride);

            for (int t = 0; t < fp->ntiles; t++) {
                d5_bg2_tile_t *tl = &ed->tile[t];
                int start = sh_eff + fp->z0[t];
                int len   = fp->vl[t];
                tl->l_off_tile = ed->l_off_s + fp->z0[t];
                tl->r_off_tile = ed->r_off   + fp->z0[t];
                if (start + len <= z_tot) {
                    tl->wrap_mode = 0;
                    tl->nlo = 0;
                } else if (start >= z_tot) {
                    tl->wrap_mode = 1;
                    tl->nlo = 0;
                } else {
                    tl->wrap_mode = 2;
                    tl->nlo = (int16_t)(z_tot - start);
                }
            }
            edge_id++;
        }
    }
    return (edge_id == D5_BG2_EDGES) ? 0 : -1;
}

void d5_bg2_work_poison(d5_bg2_work_t *w) {
    if (!w || !w->L || !w->R) return;
    size_t lc = (size_t)D5_BG2_COLS * (size_t)w->lstride;
    size_t rc = (size_t)D5_BG2_EDGES * (size_t)w->rstride;
    for (size_t i = 0; i < lc; i++) w->L[i] = (int16_t)0x5A5A;
    for (size_t i = 0; i < rc; i++) w->R[i] = (int8_t)0x5A;
}

int d5_bg2_work_sentinels_ok(const d5_bg2_work_t *w) {
    if (!w || !w->L || !w->R) return 0;
    for (int c = 0; c < D5_BG2_COLS; c++) {
        const int16_t *p = w->L + (size_t)c * (size_t)w->lstride + (size_t)(2 * w->z_tot);
        for (int s = 0; s < D5_BG2_SENT16; s++)
            if (p[s] != (int16_t)0x5A5A) return 0;
    }
    for (int e = 0; e < D5_BG2_EDGES; e++) {
        const int8_t *p = w->R + (size_t)e * (size_t)w->rstride + (size_t)w->z_tot;
        for (int s = 0; s < D5_BG2_SENT8; s++)
            if (p[s] != (int8_t)0x5A) return 0;
    }
    return 1;
}

int d5_bg2_work_mirrors_ok(const d5_bg2_work_t *w) {
    if (!w || !w->L || w->z_tot <= 0) return 0;
    for (int c = 0; c < D5_BG2_COLS; c++) {
        const int16_t *p = w->L + (size_t)c * (size_t)w->lstride;
        for (int k = 0; k < w->z_tot; k++)
            if (p[k] != p[w->z_tot + k]) return 0;
    }
    return 1;
}

int d5_bg2_scalar_syndrome_ok(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w) {
    if (!fp || !w || !w->L || w->z_tot != fp->z_tot) return -1;
    const int z = fp->z_tot;
    const int16_t *L = w->L;
    for (int r = 0; r < D5_BG2_ROWS; r++) {
        const d5_bg2_row_t *row = &fp->row[r];
        int deg = (int)row->deg;
        for (int k = 0; k < z; k++) {
            uint8_t acc = 0;
            for (int j = 0; j < deg; j++) {
                const d5_bg2_edge_t *ed = &row->e[j];
                acc ^= (L[ed->l_off_s + k] < 0) ? 1u : 0u;
            }
            if (acc != 0u) return 0;
        }
    }
    return 1;
}

static inline int16_t bg2_sat_i16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

int d5_bg2_scalar_decode_1cb(const d5_bg2_plan_t *fp, d5_bg2_work_t *w,
                             const int8_t *llr_52z, int max_iters, int early_stop,
                             uint8_t *packed_10z_bytes, int *iters_used_out) {
    if (!fp || fp->k_pack != 1 || !w || !llr_52z || max_iters < 1 || max_iters > D5_BG2_MAX_IT) return -1;
    const int z = fp->z_tot;
    int16_t *L = w->L;
    int8_t  *R = w->R;

    for (int e = 0; e < D5_BG2_EDGES; e++)
        memset(R + e * fp->rstride, 0, (size_t)z);
    for (int c = 0; c < D5_BG2_COLS; c++) {
        int16_t *dst = L + c * fp->lstride;
        const int8_t *src = llr_52z + c * z;
        for (int k = 0; k < z; k++) {
            int16_t v = (int16_t)src[k];
            dst[k] = v;
            dst[z + k] = v;
        }
    }

    int8_t q_row[D5_BG2_MAX_DEG][384];
    int used = max_iters;
    for (int it = 0; it < max_iters; it++) {
        for (int r = 0; r < D5_BG2_ROWS; r++) {
            const d5_bg2_row_t *row = &fp->row[r];
            int deg = (int)row->deg;
            for (int k = 0; k < z; k++) {
                int min1 = 127, min2 = 127, sgn = 0;
                for (int j = 0; j < deg; j++) {
                    const d5_bg2_edge_t *ed = &row->e[j];
                    int sd = (int)L[ed->l_off_s + k] - (int)R[ed->r_off + k];
                    if (sd > 127) sd = 127;
                    if (sd < -127) sd = -127;
                    int8_t qv = (int8_t)sd;
                    q_row[j][k] = qv;
                    int a = (qv < 0) ? -qv : qv;
                    sgn ^= (qv < 0) ? 1 : 0;
                    if (a < min1) { min2 = min1; min1 = a; }
                    else if (a < min2) { min2 = a; }
                }
                for (int j = 0; j < deg; j++) {
                    const d5_bg2_edge_t *ed = &row->e[j];
                    int8_t qv = q_row[j][k];
                    int a = (qv < 0) ? -qv : qv;
                    int mex = (a == min1) ? min2 : min1;
                    int mag = (mex * 3) >> 2;
                    int esgn = sgn ^ ((qv < 0) ? 1 : 0);
                    int8_t rnew = (int8_t)(esgn ? -mag : mag);
                    int8_t rold = R[ed->r_off + k];
                    R[ed->r_off + k] = rnew;
                    int16_t lnew = bg2_sat_i16((int32_t)L[ed->l_off_s + k] + (int32_t)rnew - (int32_t)rold);
                    int base = (int)ed->col * fp->lstride;
                    int pos = (int)ed->shift + k;
                    if (pos >= z) pos -= z;
                    L[base + pos] = lnew;
                    L[base + z + pos] = lnew;
                }
            }
        }
        if (early_stop && d5_bg2_scalar_syndrome_ok(fp, w) == 1) {
            used = it + 1;
            break;
        }
    }
    if (iters_used_out) *iters_used_out = used;

    if (packed_10z_bytes) {
        int nbits = D5_BG2_KB * z;
        memset(packed_10z_bytes, 0, (size_t)((nbits + 7) >> 3));
        for (int c = 0; c < D5_BG2_KB; c++) {
            const int16_t *colp = L + c * fp->lstride;
            for (int k = 0; k < z; k++) {
                int bpos = c * z + k;
                if (colp[k] < 0)
                    packed_10z_bytes[bpos >> 3] |= (uint8_t)(1u << (7 - (bpos & 7)));
            }
        }
    }
    return 0;
}

void d5_bg2_extract_hard_1cb(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w,
                             uint8_t *msg_bits_10z, uint8_t *code_bits_52z) {
    int z = fp->z_base;
    for (int c = 0; c < D5_BG2_COLS; c++) {
        const int16_t *colp = w->L + c * fp->lstride;
        for (int k = 0; k < z; k++) {
            uint8_t bit = (colp[k] < 0) ? 1u : 0u;
            if (code_bits_52z) code_bits_52z[c * z + k] = bit;
            if (c < D5_BG2_KB && msg_bits_10z) msg_bits_10z[c * z + k] = bit;
        }
    }
}

void d5_bg2_extract_hard_kpack(const d5_bg2_plan_t *fp, const d5_bg2_work_t *w,
                               int cb_idx, uint8_t *msg_bits_10z, uint8_t *code_bits_52z) {
    int z = fp->z_base;
    int kp = fp->k_pack;
    for (int c = 0; c < D5_BG2_COLS; c++) {
        const int16_t *colp = w->L + c * fp->lstride;
        for (int k = 0; k < z; k++) {
            uint8_t bit = (colp[k * kp + cb_idx] < 0) ? 1u : 0u;
            if (code_bits_52z) code_bits_52z[c * z + k] = bit;
            if (c < D5_BG2_KB && msg_bits_10z) msg_bits_10z[c * z + k] = bit;
        }
    }
}
