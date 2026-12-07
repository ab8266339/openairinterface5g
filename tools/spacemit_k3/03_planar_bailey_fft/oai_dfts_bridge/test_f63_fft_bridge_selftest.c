/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*
 * Self-test for the OAI dfts_lib bridge (f63_bailey_f43_provider.c + f63_fft_bailey.c
 * + f63_fft_bailey_plan.c) verified against f63_dfts_scalar.c (dft_implementation / idft_implementation).
 */
#define _GNU_SOURCE
#include "f43_plan.h"
#include "f63_fft_v1024.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void dft_implementation(uint8_t sizeidx, int16_t *input, int16_t *output, unsigned char scale_flag);
extern void idft_implementation(uint8_t sizeidx, int16_t *input, int16_t *output, unsigned char scale_flag);

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(void) {
    void *dl = dlopen("./libf63_bailey_f43.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }
    int (*fn_f43_dft)(const f43_plan *, const int16_t *, int16_t *, t2c_info *) =
        (int (*)(const f43_plan *, const int16_t *, int16_t *, t2c_info *))dlsym(dl, "f43_dft");
    if (!fn_f43_dft) { fprintf(stderr, "dlsym(f43_dft) failed: %s\n", dlerror()); return 2; }

    /* OAI sizeidx table in f63_dfts_scalar.c: 37 -> 1024, 50 -> 2048 */
    const struct { int n; uint8_t sizeidx; } cfgs[2] = {{1024, 37}, {2048, 50}};
    const int signs[2] = {-1, 1};
    uint64_t rng = 0x20261203F43ULL;

    for (int ci = 0; ci < 2; ci++) {
        int n = cfgs[ci].n;
        uint8_t sidx = cfgs[ci].sizeidx;
        int16_t *in  = aligned_alloc(64, (size_t)2 * (size_t)n * sizeof(int16_t));
        int16_t *out = aligned_alloc(64, (size_t)2 * (size_t)n * sizeof(int16_t));
        int16_t *ref = aligned_alloc(64, (size_t)2 * (size_t)n * sizeof(int16_t));
        for (int i = 0; i < 2 * n; i++)
            in[i] = (int16_t)((int)(splitmix64(&rng) % 4096u) - 2048);

        for (int si = 0; si < 2; si++) {
            int sign = signs[si];
            f43_plan p;
            memset(&p, 0, sizeof(p));
            p.magic = (uint32_t)F43_MAGIC;
            p.abi = (uint32_t)F43_ABI;
            p.n = n;
            p.sign = sign;
            p.ready = 1;

            t2c_info info = {0};
            if (fn_f43_dft(&p, in, out, &info) != 0) {
                fprintf(stderr, "f43_dft failed N=%d sign=%d\n", n, sign);
                return 1;
            }
            if (sign == -1) dft_implementation(sidx, in, ref, 1);
            else            idft_implementation(sidx, in, ref, 1);

            int max_lsb = 0;
            double sig = 0.0, err = 0.0;
            for (int i = 0; i < 2 * n; i++) {
                int d = abs((int)out[i] - (int)ref[i]);
                if (d > max_lsb) max_lsb = d;
                sig += (double)ref[i] * (double)ref[i];
                err += (double)d * (double)d;
            }
            double snr = (err == 0.0) ? 140.0 : 10.0 * log10(sig / err);
            if (max_lsb > 2 || snr < 55.0) {
                fprintf(stderr, "FAIL OAI DFTS bridge N=%d sign=%d max_lsb=%d snr=%.2f dB\n", n, sign, max_lsb, snr);
                return 1;
            }
            printf("[OAI_DFTS_BAILEY N=%d sign=%+d] PASS: max_lsb=%d snr=%.2f dB\n", n, sign, max_lsb, snr);
        }
        free(in); free(out); free(ref);
    }
    puts("SELFTEST 03B_OAI_DFTS_BAILEY_BRIDGE PASS");
    return 0;
}
