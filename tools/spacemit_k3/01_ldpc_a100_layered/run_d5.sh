#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results

echo "[D5] Compiling LDPC VLA, LDPC Native-1024 (1-CB + Sub-Tile Multi-CB), and End-to-End Slot Bench..."
gcc -O2 -march=rv64gcv_zba_zbb_zbc_zbs_zvbb_zvbc -fno-lto -fPIC -shared d5_ldpc_vla.c -o libd5_ldpc_vla.so
gcc -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto -fPIC -shared d5_ldpc_n1024.c -o libd5_ldpc_n1024.so
gcc -O2 -march=rv64gc -fno-tree-vectorize -fno-lto \
    d5_bench.c d5_ldpc_scalar.c d2_fft_scalar.c d3_scalar.c d4_scalar.c \
    -ldl -lpthread -lm -o d5_bench

echo "[D5] Running X100 (cpu4 + {0,1,2,3} 4W X100 pool, SPACEMIT_NO_HMP=1)..."
SPACEMIT_NO_HMP=1 ./d5_bench --mode x100 --out results/d5_x100.json

echo "[D5] Running A100 (cpu8 + Sub-Tile Multi-CB + {8,10,12,14} 4W TCM Pool + All_A100_Native_TCM)..."
./d5_bench --mode a100 --out results/d5_a100.json

echo "[D5] Running Het X100 (High-PHY) + A100-TCM (AAL_PUSCH_FEC) via fork + MAP_SHARED..."
./d5_bench --mode het --out results/d5_het.json

python3 - << 'PYEOF'
import json, subprocess, re

asm_n = subprocess.check_output(["objdump", "-d", "./libd5_ldpc_n1024.so"], text=True)
vs1r_cnt  = len(re.findall(r"\bvs[1248]r\.v\b", asm_n))
vlseg_cnt = len(re.findall(r"\bv[ls]seg\d+e\d+\.v\b", asm_n))

with open("results/d5_x100.json") as f: x = json.load(f)
with open("results/d5_a100.json") as f: a = json.load(f)
with open("results/d5_het.json")  as f: h = json.load(f)

sc_order = {
    "Scalar_X100": 0, "Scalar_A100": 1,
    "X100_RVV256": 2, "A100_VLA1024": 3,
    "A100_Native1024_1CB_DRAM": 4, "A100_Native1024_1CB_TCM": 5,
    "A100_Native1024_SubTile_Kpack2_TCM": 6, "A100_Native1024_SubTile_Kpack4_TCM": 7
}

sc_all = sorted(x["ldpc_single_core"] + a["ldpc_single_core"],
                key=lambda r: (r["z"], r["iters"], sc_order.get(r["impl"], 99)))
pool_all = a["ldpc_4worker_aal_pool"]

arch_order = {
    "Stock_X100_1C": 0, "Stock_X100_4W": 1,
    "All_A100_Native_TCM": 2,
    "Het_X100_HighPHY_A100_TCM_FEC_Serial": 3,
    "Het_X100_HighPHY_A100_TCM_FEC_Pipelined": 4,
    "Het_X100_5C_HighPHY_A100_TCM_FEC_Serial": 5,
    "Het_X100_5C_HighPHY_A100_TCM_FEC_Pipelined": 6
}
e2e_all = sorted(x["e2e_slot_pipeline"] + a["e2e_slot_pipeline"] + h["e2e_slot_pipeline"],
                 key=lambda r: (r["bw_mhz"], r["iters"], arch_order.get(r["arch"], 99)))

merged = {
    "deliverable": "k3_ldpc_and_slot",
    "archetype": "A4_BG1_LDPC_SubTile_MultiCB_and_Full_Slot_Pipeline",
    "warmup": 50,
    "trials": 200,
    "disasm_audit_libd5_ldpc_n1024": {
        "vs1r_vector_spills": vs1r_cnt,
        "vlseg_vsseg_insns": vlseg_cnt
    },
    "ldpc_single_core": sc_all,
    "ldpc_4worker_tcm_pool": pool_all,
    "e2e_slot_pipeline": e2e_all
}

with open("results/k3_ldpc_and_slot.json", "w") as f:
    json.dump(merged, f, indent=2)

with open("results/k3_ldpc_and_slot_summary.tsv", "w") as tsv:
    tsv.write("=== PART 5A: Single-Core 3GPP BG1 LDPC (0 bit errors & 0 syndrome verified) ===\n")
    tsv.write("Z\tI\timpl\tk_pack\tbatch_p50_us\tus_per_cb\tinfo_Mbps\n")
    for r in sc_all:
        tsv.write(f"{r['z']}\t{r['iters']}\t{r['impl']}\t{r['k_pack']}\t{r['stats']['p50_us']:.3f}\t{r['us_per_cb_p50']:.3f}\t{r['info_mbps']:.1f}\n")

    tsv.write("\n=== PART 5B: 4-Worker TCM AAL Pool (cpus {8,10,12,14}) ===\n")
    tsv.write("Z\tC\tI\tmode\tk_pack\tburst_p50_us\tburst_p95_us\tus_per_cb_eff\tagg_info_Mbps\n")
    for r in pool_all:
        tsv.write(f"{r['z']}\t{r['C']}\t{r['iters']}\t{r['mode']}\t{r['k_pack']}\t{r['stats']['p50_us']:.3f}\t{r['stats']['p95_us']:.3f}\t{r['us_per_cb_eff']:.3f}\t{r['agg_info_mbps']:.1f}\n")

    tsv.write("\n=== PART 5C: End-to-End 1-Slot PUSCH Uplink Pipeline (All CRC-24A == 0 verified!) ===\n")
    tsv.write("BW_MHz\tI\tarch\tslot_p50_us\tslot_p95_us\tslot_p99_us\tmeets_500us\n")
    for r in e2e_all:
        s = r["total_slot"]
        tsv.write(f"{r['bw_mhz']}\t{r['iters']}\t{r['arch']}\t{s['p50_us']:.2f}\t{s['p95_us']:.2f}\t{s['p99_us']:.2f}\t{r['meets_500us_slot']}\n")

print(f"[D5] Disasm audit: vs1r={vs1r_cnt}, vlseg={vlseg_cnt}")
print(open("results/k3_ldpc_and_slot_summary.tsv").read())
PYEOF
