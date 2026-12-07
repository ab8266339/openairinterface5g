/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__riscv_v)
#error "d4_bench.c must be compiled with -march=rv64gc -fno-tree-vectorize"
#endif

#include <dlfcn.h>
#include "k3_rt.h"
#include "d4_abi.h"

#define WARMUP 50
#define TRIALS 200

int main(int argc, char **argv) {
    const char *mode = NULL, *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
    }
    if (!mode || !out_path) return 1;

    int is_a100 = (strcmp(mode, "a100") == 0);
    int cpu = is_a100 ? 8 : 4;
    if ((is_a100 ? k3_reg_a100(cpu) : k3_pin_x100(cpu)) != 0) return 2;

    void *dl_zbc = dlopen("./libd4_zbc.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_zbc) { fprintf(stderr, "dlopen zbc: %s\n", dlerror()); return 3; }
    d4_crc24a_fn zbc_crc = (d4_crc24a_fn)dlsym(dl_zbc, "d4_zbc_crc24a");
    if (!zbc_crc) return 4;

    void *dl_vla = dlopen("./libd4_vla.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_vla) { fprintf(stderr, "dlopen vla: %s\n", dlerror()); return 5; }
    int (*fv)(d4_vec_ops_t *) = (int (*)(d4_vec_ops_t *))dlsym(dl_vla, "d4_vla_fill_ops");
    d4_vec_ops_t vla_ops;
    if (!fv || fv(&vla_ops) != 0) return 6;

    void *dl_n1024 = NULL;
    d4_vec_ops_t n1024_ops;
    k3_tcm_t tcm = {-1, -1, NULL};
    if (is_a100) {
        dl_n1024 = dlopen("./libd4_n1024_zvbc.so", RTLD_NOW | RTLD_LOCAL);
        if (!dl_n1024) { fprintf(stderr, "dlopen n1024: %s\n", dlerror()); return 7; }
        int (*fn)(d4_vec_ops_t *) = (int (*)(d4_vec_ops_t *))dlsym(dl_n1024, "d4_n1024_fill_ops");
        if (!fn || fn(&n1024_ops) != 0) return 8;
        if (k3_tcm_open(&tcm) != 0) return 9;
    }

    d4_crc24a_consts_t *consts = aligned_alloc(64, sizeof(d4_crc24a_consts_t));
    d4_crc24a_init_consts(consts);

    k3_pmu_t pmu;
    k3_pmu_open(&pmu);

    FILE *fp = fopen(out_path, "w");
    if (!fp) return 10;
    fprintf(fp, "{\n  \"mode\": \"%s\",\n  \"cpu\": %d,\n", mode, cpu);

    /* ================= (a) Deinterleave + Saturating HARQ + Sign-Bit Pack ================= */
    fprintf(fp, "  \"rate_recovery_bitpack\": [\n");
    const uint32_t Es[3]   = {6900, 14628, 25344};
    const uint8_t  Qms[3]  = {2,    4,     6};
    const uint32_t Ncbs[3] = {14784, 25344, 25344};
    double samples[TRIALS];
    int first_rec = 1;

    for (int ci = 0; ci < 3; ci++) {
        uint32_t E = Es[ci], Ncb = Ncbs[ci];
        uint8_t Qm = Qms[ci];
        uint32_t nbytes = (Ncb + 7u) >> 3;

        int8_t *llr_in    = aligned_alloc(64, E + 128);
        int8_t *harq_e    = aligned_alloc(64, E + 128);
        int8_t *harq_prev = aligned_alloc(64, Ncb + 128);
        int8_t *harq_ref  = aligned_alloc(64, Ncb + 128);
        int8_t *harq_out  = aligned_alloc(64, Ncb + 128);
        uint8_t *pk_ref   = aligned_alloc(64, nbytes + 64);
        uint8_t *pk_out   = aligned_alloc(64, nbytes + 64);

        uint64_t st = F64_SEED_BASE + E;
        for (uint32_t i = 0; i < E; i++) llr_in[i] = (int8_t)((int)(f64_splitmix64(&st) % 201ULL) - 100);
        for (uint32_t i = 0; i < Ncb; i++) harq_prev[i] = (int8_t)((int)(f64_splitmix64(&st) % 121ULL) - 60);

        d4_scalar_rr_pack(llr_in, harq_e, harq_prev, harq_ref, pk_ref, E, Qm, Ncb);

        const int n_arms = is_a100 ? 4 : 2;
        for (int ai = 0; ai < n_arms; ai++) {
            const char *aname = NULL;
            d4_rr_pack_fn fn_rr = NULL;
            int8_t *he_buf = harq_e, *ho_buf = harq_out;
            if (!is_a100) {
                aname = (ai == 0) ? "Scalar_X100" : "X100_RVV256";
                fn_rr = (ai == 0) ? d4_scalar_rr_pack : vla_ops.rr_pack;
            } else {
                if (ai == 0) { aname = "Scalar_A100"; fn_rr = d4_scalar_rr_pack; }
                else if (ai == 1) { aname = "A100_VLA1024"; fn_rr = vla_ops.rr_pack; }
                else if (ai == 2) { aname = "A100_Native1024_Zvbb_DRAM"; fn_rr = n1024_ops.rr_pack; }
                else {
                    aname = "A100_Native1024_Zvbb_TCM";
                    fn_rr = n1024_ops.rr_pack;
                    he_buf = (int8_t *)(tcm.base + 0);
                    ho_buf = (int8_t *)(tcm.base + 65536);
                }
            }

            memset(ho_buf, 0, Ncb);
            memset(pk_out, 0, nbytes);
            fn_rr(llr_in, he_buf, harq_prev, ho_buf, pk_out, E, Qm, Ncb);
            if (memcmp(ho_buf, harq_ref, Ncb) != 0 || memcmp(pk_out, pk_ref, nbytes) != 0) {
                fprintf(stderr, "VERIFY FAIL RR %s E=%u\n", aname, E);
                return 20;
            }

            int batch = (ai == 0) ? 1 : 8;
            for (int w = 0; w < WARMUP; w++) {
                for (int b = 0; b < batch; b++) fn_rr(llr_in, he_buf, harq_prev, ho_buf, pk_out, E, Qm, Ncb);
            }
            uint64_t cyc = 0, ins = 0;
            k3_pmu_start(&pmu);
            for (int t = 0; t < TRIALS; t++) {
                double t0 = f64_now_us();
                for (int b = 0; b < batch; b++) fn_rr(llr_in, he_buf, harq_prev, ho_buf, pk_out, E, Qm, Ncb);
                samples[t] = (f64_now_us() - t0) / (double)batch;
            }
            k3_pmu_stop(&pmu, &cyc, &ins);
            f64_stats_t s = f64_compute_stats(samples, TRIALS);
            double mbps = ((double)E / s.p50_us); /* Msoftbits/s */

            if (!first_rec) fprintf(fp, ",\n");
            first_rec = 0;
            fprintf(fp, "    {\"impl\":\"%s\",\"E\":%u,\"Qm\":%u,\"Ncb\":%u,\"bit_exact\":true,\"msoftbits_per_s\":%.1f,\"cycles\":%.1f,\"stats\":",
                    aname, E, Qm, Ncb, mbps, (double)cyc / (TRIALS * batch));
            k3_print_stats_json(fp, &s);
            fprintf(fp, "}");
        }

        free(llr_in); free(harq_e); free(harq_prev); free(harq_ref); free(harq_out); free(pk_ref); free(pk_out);
    }
    fprintf(fp, "\n  ],\n");

    /* ================= (b) 3GPP CRC-24A (0x1864CFB) ================= */
    fprintf(fp, "  \"crc24a\": [\n");
    const size_t lens[3] = {1024, 4096, 16384};
    first_rec = 1;

    /* Extra odd-length torturing check (1437 bytes) against f64_crc24a_ref_bitwise */
    {
        uint8_t odd_buf[1437];
        uint64_t st = F64_SEED_BASE ^ 0x9999ULL;
        for (size_t i = 0; i < sizeof(odd_buf); i++) odd_buf[i] = (uint8_t)f64_splitmix64(&st);
        uint32_t ref_odd = f64_crc24a_ref_bitwise(odd_buf, sizeof(odd_buf));
        if (d4_scalar_crc24a_lut(consts, odd_buf, sizeof(odd_buf)) != ref_odd ||
            zbc_crc(consts, odd_buf, sizeof(odd_buf)) != ref_odd ||
            vla_ops.crc24a_128b(consts, odd_buf, sizeof(odd_buf)) != ref_odd ||
            (is_a100 && (n1024_ops.crc24a_128b(consts, odd_buf, sizeof(odd_buf)) != ref_odd ||
                         n1024_ops.crc24a_256b(consts, odd_buf, sizeof(odd_buf)) != ref_odd))) {
            fprintf(stderr, "VERIFY FAIL odd-length 1437B CRC-24A!\n");
            return 30;
        }
    }

    for (int li = 0; li < 3; li++) {
        size_t len = lens[li];
        uint8_t *payload = aligned_alloc(64, len + 64);
        uint64_t st = F64_SEED_BASE + (uint64_t)len;
        for (size_t i = 0; i < len; i++) payload[i] = (uint8_t)f64_splitmix64(&st);

        uint32_t ref_crc = f64_crc24a_ref_bitwise(payload, len);

        const int n_arms = is_a100 ? 5 : 3;
        for (int ai = 0; ai < n_arms; ai++) {
            const char *aname = NULL;
            d4_crc24a_fn fn_crc = NULL;
            const uint8_t *pay_ptr = payload;
            const d4_crc24a_consts_t *c_ptr = consts;

            if (!is_a100) {
                if (ai == 0) { aname = "ByteLUT_Scalar_X100"; fn_crc = d4_scalar_crc24a_lut; }
                else if (ai == 1) { aname = "Zbc_64b_clmul_X100"; fn_crc = zbc_crc; }
                else { aname = "X100_RVV256_Zvbc_32B"; fn_crc = vla_ops.crc24a_128b; }
            } else {
                if (ai == 0) { aname = "ByteLUT_Scalar_A100"; fn_crc = d4_scalar_crc24a_lut; }
                else if (ai == 1) { aname = "Zbc_64b_clmul_A100"; fn_crc = zbc_crc; }
                else if (ai == 2) { aname = "A100_Native1024_Zvbc_128B"; fn_crc = n1024_ops.crc24a_128b; }
                else if (ai == 3) { aname = "A100_Native1024_Zvbc_256B"; fn_crc = n1024_ops.crc24a_256b; }
                else {
                    aname = "A100_Native1024_Zvbc_256B_TCM";
                    fn_crc = n1024_ops.crc24a_256b;
                    memcpy(tcm.base, payload, len);
                    memcpy(tcm.base + 65536, consts, sizeof(*consts));
                    pay_ptr = tcm.base;
                    c_ptr   = (const d4_crc24a_consts_t *)(tcm.base + 65536);
                }
            }

            uint32_t got = fn_crc(c_ptr, pay_ptr, len);
            if (got != ref_crc) {
                fprintf(stderr, "VERIFY FAIL CRC-24A %s len=%zu got=0x%06x ref=0x%06x\n",
                        aname, len, got, ref_crc);
                return 31;
            }

            int batch = (ai == 0) ? 4 : 32;
            volatile uint32_t guard = 0;
            for (int w = 0; w < WARMUP; w++) {
                for (int b = 0; b < batch; b++) guard ^= fn_crc(c_ptr, pay_ptr, len);
            }
            uint64_t cyc = 0, ins = 0;
            k3_pmu_start(&pmu);
            for (int t = 0; t < TRIALS; t++) {
                double t0 = f64_now_us();
                uint32_t acc_g = 0;
                for (int b = 0; b < batch; b++) acc_g ^= fn_crc(c_ptr, pay_ptr, len);
                samples[t] = (f64_now_us() - t0) / (double)batch;
                guard ^= acc_g;
            }
            k3_pmu_stop(&pmu, &cyc, &ins);
            (void)guard;

            f64_stats_t s = f64_compute_stats(samples, TRIALS);
            double cyc_call = (double)cyc / (double)(TRIALS * batch);
            double gbps = ((double)len * 8.0 / (s.p50_us * 1e-6)) / 1e9;
            double gb_per_s = ((double)len / (s.p50_us * 1e-6)) / 1e9;
            double cyc_per_byte = cyc_call / (double)len;

            if (!first_rec) fprintf(fp, ",\n");
            first_rec = 0;
            fprintf(fp, "    {\"impl\":\"%s\",\"payload_bytes\":%zu,\"crc24a_hex\":\"0x%06X\",\"bit_exact_vs_ref\":true,\"gbps_bits\":%.3f,\"gb_per_s_bytes\":%.3f,\"cycles\":%.1f,\"cycles_per_byte\":%.4f,\"stats\":",
                    aname, len, got, gbps, gb_per_s, cyc_call, cyc_per_byte);
            k3_print_stats_json(fp, &s);
            fprintf(fp, "}");
        }

        free(payload);
    }
    fprintf(fp, "\n  ]\n}\n");
    fclose(fp);

    if (is_a100) { k3_tcm_close(&tcm); dlclose(dl_n1024); }
    k3_pmu_close(&pmu);
    dlclose(dl_vla);
    dlclose(dl_zbc);
    free(consts);
    return 0;
}
