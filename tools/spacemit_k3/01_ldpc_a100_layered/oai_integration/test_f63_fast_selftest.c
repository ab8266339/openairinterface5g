/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * End-to-end self-test for the OAI AAL/FEC integration path:
 *   - t5q_graph_load (5G_bg1.csv + bg1_z384.h) across Z in {224, 288, 352, 384}
 *   - f63_ldpc_fast_plan_init + libf63_ldpc_v1024_fast.so
 *   - f63_ldpc_v1024_fast_prepare_i8 / fast_kernel (up to 20 iters + early stop)
 *   - f63_ldpc_v1024_syndrome_ok / fast_export_packed / sentinel integrity
 *   - f63_ldpc_v1024_decode_oai_cb (full OAI harq_d + filler + CRC callback path)
 *   - f63_ldpc_v1024_deinterleave_rm (Qm={2,4,6,8}, clear=1/0, wrap-around, filler skip)
 */
#define _GNU_SOURCE
#include "../../common_oran_vec.h"
#include "f63_ldpc_v1024_fast.h"
#include "t6z_layout.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *load_sym(void *h, const char *sym) {
    void *p = dlsym(h, sym);
    if (!p) { fprintf(stderr, "dlsym(%s) failed: %s\n", sym, dlerror()); exit(2); }
    return p;
}

static int16_t sat_add_i16(int16_t a, int16_t b) {
    int32_t s = (int32_t)a + (int32_t)b;
    if (s > 32767) return 32767;
    if (s < -32768) return -32768;
    return (int16_t)s;
}

static void ref_deinterleave_rm(const int16_t *llr_f, int16_t *harq_e, int16_t *harq_d,
                                uint32_t E, uint8_t Qm, uint32_t N, uint32_t Ncb,
                                uint32_t k0, uint8_t clear, uint32_t F, uint32_t Foffset) {
    uint32_t eqm = E / Qm;
    for (uint32_t i = 0; i < eqm; i++)
        for (uint8_t j = 0; j < Qm; j++)
            harq_e[j * eqm + i] = llr_f[i * Qm + j];
    if (clear == 1) memset(harq_d, 0, (size_t)N * sizeof(int16_t));
    uint32_t k = 0, ind = k0;
    while (k < E) {
        if (ind >= Foffset && ind < Foffset + F) {
            ind = Foffset + F;
            if (ind >= Ncb) ind = 0;
            continue;
        }
        harq_d[ind] = sat_add_i16(harq_d[ind], harq_e[k]);
        k++;
        ind++;
        if (ind >= Ncb) ind = 0;
    }
}

static const uint8_t *g_expect_bytes = NULL;
static uint32_t g_expect_nbits = 0;
static int mock_oai_crc(uint8_t *decoded_bytes, uint32_t n_bits, uint8_t crc_type) {
    (void)crc_type;
    if (n_bits != g_expect_nbits) return 0;
    uint32_t nb = (n_bits + 7u) >> 3;
    return memcmp(decoded_bytes, g_expect_bytes, nb) == 0 ? 1 : 0;
}

int main(void) {
    void *dl = dlopen("./libf63_ldpc_v1024_fast.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }

    int (*fn_prep)(const f63_ldpc_fast_plan *, t5q_work *, const int8_t *) = load_sym(dl, "f63_ldpc_v1024_fast_prepare_i8");
    int (*fn_kern)(const f63_ldpc_fast_plan *, t5q_work *, int, int, int *) = load_sym(dl, "f63_ldpc_v1024_fast_kernel");
    int (*fn_synd)(const f63_ldpc_fast_plan *, const t5q_work *) = load_sym(dl, "f63_ldpc_v1024_syndrome_ok");
    int (*fn_exp)(const f63_ldpc_fast_plan *, const t5q_work *, uint8_t *, size_t, int, int) = load_sym(dl, "f63_ldpc_v1024_fast_export_packed");
    int (*fn_rm)(const int16_t *, int16_t *, int16_t *, uint32_t, uint8_t, uint32_t, uint32_t, uint32_t, uint8_t, uint32_t, uint32_t) =
        load_sym(dl, "f63_ldpc_v1024_deinterleave_rm");
    int (*fn_oai)(const f63_ldpc_fast_plan *, t5q_work *, const int16_t *, int, int, int, int, int, int,
                  uint8_t *, size_t, uint8_t, f63_oai_crc_fn, int *, int *) = load_sym(dl, "f63_ldpc_v1024_decode_oai_cb");

    t5q_graphs graphs;
    char err[256] = {0};
    if (t5q_graph_load("./data/5G_bg1.csv", "./data/bg1_z384.h", &graphs, err, sizeof(err)) != 0) {
        fprintf(stderr, "t5q_graph_load failed: %s\n", err);
        return 1;
    }

    const int zs[] = {224, 288, 352, 384};
    uint64_t rng = 0x20261203F63ULL;
    for (int zi = 0; zi < 4; zi++) {
        int z = zs[zi];
        const t5q_graph *g = t5q_graph_by_z(&graphs, z);
        if (!g) { fprintf(stderr, "missing graph Z=%d\n", z); return 1; }

        t5q_work w;
        if (t5q_work_init(&w, g) != 0) return 1;
        if (w.lstride != (int)T6Z_LSTRIDE(z) || w.rstride != (int)T6Z_RSTRIDE(z)) {
            fprintf(stderr, "stride mismatch Z=%d\n", z);
            return 1;
        }
        f63_ldpc_fast_plan fp;
        if (f63_ldpc_fast_plan_init(&fp, g, w.lstride, w.rstride) != 0) {
            fprintf(stderr, "plan init failed Z=%d\n", z);
            return 1;
        }

        int k_bits = 22 * z;
        int f_bits = 48;
        int kprime = k_bits - f_bits;
        int nbytes = (k_bits + 7) >> 3;

        uint8_t *msg = calloc((size_t)k_bits, 1);
        uint8_t *cw  = calloc((size_t)(68 * z), 1);
        int8_t  *llr = calloc((size_t)(68 * z), 1);
        int16_t *harq_d = calloc((size_t)(66 * z), sizeof(int16_t));
        uint8_t *expect = calloc((size_t)nbytes, 1);
        uint8_t *out    = calloc((size_t)nbytes, 1);

        for (int b = 0; b < kprime; b++) {
            uint8_t bit = (uint8_t)(f64_splitmix64(&rng) & 1u);
            msg[b] = bit;
            if (bit) expect[b >> 3] |= (uint8_t)(1u << (7 - (b & 7)));
        }
        /* Filler bits [kprime..k_bits) are 0 */
        if (f64_bg1_encode_bits(z, msg, cw) != 0 || f64_bg1_check_syndrome(z, cw) != 0) {
            fprintf(stderr, "encode/syndrome failed Z=%d\n", z);
            return 1;
        }

        for (int i = 0; i < 68 * z; i++) {
            int val = cw[i] ? -36 : 36;
            /* Inject controlled noise + 3% moderate flips on non-punctured, non-filler positions */
            if (i >= 2 * z && !(i >= kprime && i < k_bits)) {
                int n = (int)(f64_splitmix64(&rng) % 21u) - 10;
                val += n;
                if ((f64_splitmix64(&rng) % 100u) < 3u) val = -val / 2;
            }
            if (i < 2 * z) val = 0;
            if (i >= kprime && i < k_bits) val = 127;
            if (val > 127) val = 127;
            if (val < -128) val = -128;
            llr[i] = (int8_t)val;
            if (i >= 2 * z) harq_d[i - 2 * z] = (int16_t)val;
        }

        /* Test 1: direct fast_prepare + fast_kernel (max_iters=20, early_stop=1) */
        int iters_used = -1;
        if (fn_prep(&fp, &w, llr) != 0) { fprintf(stderr, "prep failed Z=%d\n", z); return 1; }
        if (fn_kern(&fp, &w, 20, 1, &iters_used) != 0) { fprintf(stderr, "kern failed Z=%d\n", z); return 1; }
        if (fn_synd(&fp, &w) != 1) { fprintf(stderr, "syndrome not satisfied Z=%d\n", z); return 1; }
        if (fn_exp(&fp, &w, out, (size_t)nbytes, k_bits, f_bits) != nbytes) {
            fprintf(stderr, "export failed Z=%d\n", z);
            return 1;
        }
        if (memcmp(out, expect, (size_t)nbytes) != 0) {
            fprintf(stderr, "decoded bytes mismatch Z=%d\n", z);
            return 1;
        }
        if (t5q_work_sentinels(&w) != 0) {
            fprintf(stderr, "sentinel corrupted Z=%d\n", z);
            return 1;
        }

        /* Test 2: full OAI decode_oai_cb with early stop + CRC callback */
        memset(out, 0, (size_t)nbytes);
        g_expect_bytes = expect;
        g_expect_nbits = (uint32_t)kprime;
        int crc_ok = 0, oai_iters = -1;
        if (fn_oai(&fp, &w, harq_d, z, kprime, k_bits, 68, 20, 1,
                   out, (size_t)nbytes, 0, mock_oai_crc, &crc_ok, &oai_iters) != 0 ||
            !crc_ok || memcmp(out, expect, (size_t)nbytes) != 0 || t5q_work_sentinels(&w) != 0) {
            fprintf(stderr, "decode_oai_cb failed Z=%d crc_ok=%d iters=%d\n", z, crc_ok, oai_iters);
            return 1;
        }
        printf("[F63_LDPC_V1024_FAST Z=%d] PASS: early_stop iters=%d/20, oai_cb iters=%d/20, crc_ok=1, sentinels=OK\n",
               z, iters_used, oai_iters);

        free(msg); free(cw); free(llr); free(harq_d); free(expect); free(out);
        t5q_work_free(&w);
    }

    /* Test 3: f63_ldpc_v1024_deinterleave_rm across Qm={2,4,6,8}, clear={1,0} */
    struct { uint32_t E; uint8_t Qm; uint32_t N; uint32_t Ncb; uint32_t k0; uint32_t F; uint32_t Foff; } cases[] = {
        {1024, 2, 2048, 1536, 0,   48, 512},
        {4096, 4, 4096, 3072, 256, 64, 1024},
        {6000, 6, 4608, 4096, 512, 96, 2000},
        {8192, 8, 8448, 6144, 768, 80, 3000},
    };
    for (size_t ic = 0; ic < sizeof(cases) / sizeof(cases[0]); ic++) {
        uint32_t E = cases[ic].E, N = cases[ic].N, Ncb = cases[ic].Ncb;
        uint32_t k0 = cases[ic].k0, F = cases[ic].F, Foff = cases[ic].Foff;
        uint8_t Qm = cases[ic].Qm;
        int16_t *in_f  = aligned_alloc(64, (size_t)E * sizeof(int16_t));
        int16_t *he_v  = aligned_alloc(64, (size_t)E * sizeof(int16_t));
        int16_t *he_r  = aligned_alloc(64, (size_t)E * sizeof(int16_t));
        int16_t *hd_v  = aligned_alloc(64, (size_t)N * sizeof(int16_t));
        int16_t *hd_r  = aligned_alloc(64, (size_t)N * sizeof(int16_t));
        for (uint32_t i = 0; i < E; i++) in_f[i] = (int16_t)((int)(f64_splitmix64(&rng) % 40000u) - 20000);
        for (uint32_t i = 0; i < N; i++) hd_v[i] = hd_r[i] = (int16_t)((int)(f64_splitmix64(&rng) % 40000u) - 20000);

        for (uint8_t clr = 1; ; clr = 0) {
            ref_deinterleave_rm(in_f, he_r, hd_r, E, Qm, N, Ncb, k0, clr, F, Foff);
            if (fn_rm(in_f, he_v, hd_v, E, Qm, N, Ncb, k0, clr, F, Foff) != 0 ||
                memcmp(he_v, he_r, (size_t)E * sizeof(int16_t)) != 0 ||
                memcmp(hd_v, hd_r, (size_t)N * sizeof(int16_t)) != 0) {
                fprintf(stderr, "FAIL deinterleave_rm Qm=%u clr=%u\n", Qm, clr);
                return 1;
            }
            if (clr == 0) break;
        }
        free(in_f); free(he_v); free(he_r); free(hd_v); free(hd_r);
    }
    printf("[F63_DEINTERLEAVE_RM] PASS: Qm={2,4,6,8} clear={1,0} wrap+filler bit-exact\n");
    puts("SELFTEST 01B_F63_OAI_LDPC_BRIDGE PASS");
    return 0;
}
