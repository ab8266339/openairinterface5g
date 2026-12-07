/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#if defined(__riscv_v)
#error "d5_ldpc_scalar.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include "d5_ldpc_abi.h"
#include "../f64_3gpp_bg_tables.h"
#include <string.h>

static int fill_tiles_ztot(int z_tot, int *ntiles, int z0[D5_MAX_TILES], int vl[D5_MAX_TILES]) {
    memset(z0, 0, sizeof(int) * D5_MAX_TILES);
    memset(vl, 0, sizeof(int) * D5_MAX_TILES);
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

int d5_ldpc_plan_init(d5_ldpc_plan_t *fp, int z_base, int k_pack) {
    if (!fp || z_base <= 0 || (k_pack != 1 && k_pack != 2 && k_pack != 4)) return -1;
    int ils = f64_bg1_ils_for_z(z_base);
    if (ils < 0) return -1;
    int z_tot = z_base * k_pack;
    if (k_pack > 1 && z_tot != 128) return -1;

    memset(fp, 0, sizeof(*fp));
    fp->z_base  = z_base;
    fp->k_pack  = k_pack;
    fp->z_tot   = z_tot;
    fp->lstride = D5_LSTRIDE(z_tot);
    fp->rstride = D5_RSTRIDE(z_tot);
    if (fill_tiles_ztot(z_tot, &fp->ntiles, fp->z0, fp->vl) != 0) return -1;

    int edge_id = 0;
    for (int r = 0; r < D5_BG1_ROWS; r++) {
        int e_beg = (int)f64_bg1_row_ptr[r];
        int e_end = (int)f64_bg1_row_ptr[r + 1];
        int deg = e_end - e_beg;
        d5_row_desc_t *row = &fp->row[r];
        row->edge0 = (uint16_t)edge_id;
        row->deg   = (uint8_t)deg;

        for (int j = 0; j < deg; j++) {
            int col    = (int)f64_bg1_col_idx[e_beg + j];
            int sh_b   = (int)(f64_bg1_shifts[ils][e_beg + j] % (uint16_t)z_base);
            int sh_eff = sh_b * k_pack;
            int base   = col * fp->lstride;

            d5_edge_desc_t *ed = &row->e[j];
            ed->col     = (uint16_t)col;
            ed->shift   = (uint16_t)sh_eff;
            ed->l_off_s = (int32_t)(base + sh_eff);
            ed->r_off   = (int32_t)(edge_id * fp->rstride);

            for (int t = 0; t < fp->ntiles; t++) {
                d5_tile_desc_t *tl = &ed->tile[t];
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
    return (edge_id == D5_BG1_EDGES) ? 0 : -1;
}

static inline int16_t sat_i16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

int d5_scalar_decode_1cb(const d5_ldpc_plan_t *fp, d5_ldpc_work_t *w,
                         const int8_t *llr_68z, int iters, uint8_t *packed_22z_bytes) {
    if (!fp || fp->k_pack != 1 || !w || !llr_68z) return -1;
    const int z = fp->z_tot;
    int16_t *L = w->L;
    int8_t  *R = w->R;

    for (int e = 0; e < D5_BG1_EDGES; e++) {
        memset(R + e * fp->rstride, 0, (size_t)z);
    }
    for (int c = 0; c < D5_BG1_COLS; c++) {
        int16_t *dst = L + c * fp->lstride;
        const int8_t *src = llr_68z + c * z;
        for (int k = 0; k < z; k++) {
            int16_t v = (int16_t)src[k];
            dst[k] = v;
            dst[z + k] = v;
        }
    }

    int8_t q_row[D5_BG1_MAX_DEG][384];
    for (int it = 0; it < iters; it++) {
        for (int r = 0; r < D5_BG1_ROWS; r++) {
            const d5_row_desc_t *row = &fp->row[r];
            int deg = (int)row->deg;
            for (int k = 0; k < z; k++) {
                int min1 = 127, min2 = 127, sgn = 0;
                for (int j = 0; j < deg; j++) {
                    const d5_edge_desc_t *ed = &row->e[j];
                    int16_t lv = L[ed->l_off_s + k];
                    int8_t  rv = R[ed->r_off + k];
                    int sd = (int)lv - (int)rv;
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
                    const d5_edge_desc_t *ed = &row->e[j];
                    int8_t qv = q_row[j][k];
                    int a = (qv < 0) ? -qv : qv;
                    int mex = (a == min1) ? min2 : min1;
                    int mag = (mex * 3) >> 2;
                    int esgn = sgn ^ ((qv < 0) ? 1 : 0);
                    int8_t rnew = (int8_t)(esgn ? -mag : mag);
                    int8_t rold = R[ed->r_off + k];
                    R[ed->r_off + k] = rnew;
                    int16_t lnew = sat_i16((int32_t)L[ed->l_off_s + k] + (int32_t)rnew - (int32_t)rold);
                    int base = (int)ed->col * fp->lstride;
                    int pos  = ((int)ed->shift + k);
                    if (pos >= z) pos -= z;
                    L[base + pos] = lnew;
                    L[base + z + pos] = lnew;
                }
            }
        }
    }

    if (packed_22z_bytes) {
        int nbits = D5_BG1_KB * z;
        memset(packed_22z_bytes, 0, (size_t)((nbits + 7) >> 3));
        for (int c = 0; c < D5_BG1_KB; c++) {
            const int16_t *colp = L + c * fp->lstride;
            for (int k = 0; k < z; k++) {
                int bpos = c * z + k;
                if (colp[k] < 0) {
                    packed_22z_bytes[bpos >> 3] |= (uint8_t)(1u << (7 - (bpos & 7)));
                }
            }
        }
    }
    return 0;
}

void d5_extract_hard_code_1cb(const d5_ldpc_plan_t *fp, const d5_ldpc_work_t *w,
                              uint8_t *msg_bits_22z, uint8_t *code_bits_68z) {
    int z = fp->z_base;
    for (int c = 0; c < D5_BG1_COLS; c++) {
        const int16_t *colp = w->L + c * fp->lstride;
        for (int k = 0; k < z; k++) {
            uint8_t bit = (colp[k] < 0) ? 1u : 0u;
            code_bits_68z[c * z + k] = bit;
            if (c < D5_BG1_KB && msg_bits_22z) msg_bits_22z[c * z + k] = bit;
        }
    }
}

void d5_extract_hard_code_kpack(const d5_ldpc_plan_t *fp, const d5_ldpc_work_t *w,
                                int cb_idx, uint8_t *msg_bits_22z, uint8_t *code_bits_68z) {
    int z = fp->z_base;
    int kp = fp->k_pack;
    for (int c = 0; c < D5_BG1_COLS; c++) {
        const int16_t *colp = w->L + c * fp->lstride;
        for (int k = 0; k < z; k++) {
            uint8_t bit = (colp[k * kp + cb_idx] < 0) ? 1u : 0u;
            code_bits_68z[c * z + k] = bit;
            if (c < D5_BG1_KB && msg_bits_22z) msg_bits_22z[c * z + k] = bit;
        }
    }
}
