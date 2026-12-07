#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results

echo "[D2] Compiling Scalar, VLA FFTW3f, and Native-1024 Zero-Spill Bailey FFT..."
gcc -O2 -march=rv64gcv_zba_zbb_zbc_zbs_zvbb_zvbc -fno-lto -fPIC -shared d2_fft_vla_fftw.c -lfftw3f -lm -o libd2_fftw_vla.so
gcc -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto -fPIC -shared d2_fft_bailey_n1024.c -o libd2_bailey_n1024.so
gcc -O2 -march=rv64gc -fno-tree-vectorize -fno-lto d2_fft_bench.c d2_fft_scalar.c -ldl -lm -o d2_fft_bench

echo "[D2] Running X100 (cpu4, SPACEMIT_NO_HMP=1)..."
SPACEMIT_NO_HMP=1 ./d2_fft_bench --mode x100 --out results/d2_x100.json

echo "[D2] Running A100 (cpu8, VLEN=1024 + TCM)..."
./d2_fft_bench --mode a100 --out results/d2_a100.json

python3 - << 'PYEOF'
import json, subprocess, re

out_asm = subprocess.check_output(["objdump", "-d", "./libd2_bailey_n1024.so"], text=True)
vs1r_cnt = len(re.findall(r"\bvs[1248]r\.v\b", out_asm))
vlseg_cnt = len(re.findall(r"\bvlseg\d+e\d+\.v\b", out_asm))
vrgather_cnt = len(re.findall(r"\bvrgather\b", out_asm))

with open("results/d2_x100.json") as f: x = json.load(f)
with open("results/d2_a100.json") as f: a = json.load(f)

all_rows = x["results"] + a["results"]
# Sort by n_fft then order of interest
order = {"Scalar_X100": 0, "Scalar_A100": 1, "X100_RVV256_FFTW3f": 2, "A100_VLA_FFTW3f": 3,
         "A100_Native1024_Bailey_L1": 4, "A100_Native1024_Bailey_TCM": 5}
all_rows.sort(key=lambda r: (r["n_fft"], order.get(r["impl"], 99)))

merged = {
    "deliverable": "k3_fft_results",
    "archetype": "A1_AAL_FFT",
    "warmup": 50,
    "trials": 200,
    "seed": "0x20261118 + N",
    "bailey_n1024_disasm_audit": {
        "vs1r_vector_spills": vs1r_cnt,
        "vlseg_instructions": vlseg_cnt,
        "vrgather_instructions": vrgather_cnt
    },
    "results": all_rows
}

with open("results/k3_fft_results.json", "w") as f:
    json.dump(merged, f, indent=2)

with open("results/k3_fft_summary.tsv", "w") as tsv:
    tsv.write("n_fft\timpl\tsingle_p50_us\tsingle_p95_us\tsingle_p99_us\tslot14_p50_us\tslot_per_sym_us\tmax_lsb_err\tsnr_db\n")
    for r in all_rows:
        s1 = r["single_symbol_1xN"]
        s14 = r["slot_14xN"]
        tsv.write(f"{r['n_fft']}\t{r['impl']}\t{s1['p50_us']:.3f}\t{s1['p95_us']:.3f}\t{s1['p99_us']:.3f}\t{s14['p50_us']:.3f}\t{r['slot_per_symbol_p50_us']:.3f}\t{r['max_lsb_err']}\t{r['snr_db']:.2f}\n")

print(f"[D2] Disasm audit: vs1r={vs1r_cnt}, vlseg={vlseg_cnt}, vrgather={vrgather_cnt}")
print(open("results/k3_fft_summary.tsv").read())
PYEOF
