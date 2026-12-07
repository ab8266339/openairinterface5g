#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results

echo "[D4] Compiling Scalar, 64-bit Zbc, RVV VLA, and A100 Native-1024 Zvbb+Zvbc..."
gcc -O2 -march=rv64gc_zba_zbb_zbc_zbs -fno-tree-vectorize -fno-lto -fPIC -shared d4_zbc.c d4_scalar.c -o libd4_zbc.so
gcc -O2 -march=rv64gcv_zba_zbb_zbc_zbs_zvbb_zvbc -fno-lto -fPIC -shared d4_vla.c -o libd4_vla.so
gcc -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto -fPIC -shared d4_n1024_zvbc.c -o libd4_n1024_zvbc.so
gcc -O2 -march=rv64gc -fno-tree-vectorize -fno-lto d4_bench.c d4_scalar.c -ldl -o d4_bench

echo "[D4] Verifying Zvbc & Zvbb vector instructions in libd4_n1024_zvbc.so..."
objdump -d ./libd4_n1024_zvbc.so | grep -E "vclmul|vbrev8|vrev8|vsm\.v" | head -n 25 > results/d4_zvbc_disasm_proof.txt
cat results/d4_zvbc_disasm_proof.txt

echo "[D4] Running X100 (cpu4, SPACEMIT_NO_HMP=1)..."
SPACEMIT_NO_HMP=1 ./d4_bench --mode x100 --out results/d4_x100.json

echo "[D4] Running A100 (cpu8, VLEN=1024 + Zvbb + Zvbc + TCM)..."
./d4_bench --mode a100 --out results/d4_a100.json

python3 - << 'PYEOF'
import json, subprocess, re

asm_zvbc = subprocess.check_output(["objdump", "-d", "./libd4_n1024_zvbc.so"], text=True)
vclmul_vv  = len(re.findall(r"\bvclmul\.v[vx]\b", asm_zvbc))
vclmulh_vv = len(re.findall(r"\bvclmulh\.v[vx]\b", asm_zvbc))
vrev8_v    = len(re.findall(r"\bvrev8\.v\b", asm_zvbc))
vbrev8_v   = len(re.findall(r"\bvbrev8\.v\b", asm_zvbc))
vsm_v      = len(re.findall(r"\bvsm\.v\b", asm_zvbc))

if vclmul_vv == 0 or vclmulh_vv == 0:
    raise RuntimeError("FATAL: vclmul/vclmulh not found in libd4_n1024_zvbc.so!")

with open("results/d4_x100.json") as f: x = json.load(f)
with open("results/d4_a100.json") as f: a = json.load(f)

rr_order = {"Scalar_X100": 0, "Scalar_A100": 1, "X100_RVV256": 2, "A100_VLA1024": 3,
            "A100_Native1024_Zvbb_DRAM": 4, "A100_Native1024_Zvbb_TCM": 5}
crc_order = {"ByteLUT_Scalar_X100": 0, "ByteLUT_Scalar_A100": 1,
             "Zbc_64b_clmul_X100": 2, "Zbc_64b_clmul_A100": 3,
             "X100_RVV256_Zvbc_32B": 4,
             "A100_Native1024_Zvbc_128B": 5, "A100_Native1024_Zvbc_256B": 6,
             "A100_Native1024_Zvbc_256B_TCM": 7}

rr_all = sorted(x["rate_recovery_bitpack"] + a["rate_recovery_bitpack"],
                key=lambda r: (r["E"], rr_order.get(r["impl"], 99)))
crc_all = sorted(x["crc24a"] + a["crc24a"],
                 key=lambda r: (r["payload_bytes"], crc_order.get(r["impl"], 99)))

merged = {
    "deliverable": "k3_bitstream_crc",
    "archetype": "A3_Bitstream_RateRecovery_Zvbb_and_Zvbc_CRC24A",
    "warmup": 50,
    "trials": 200,
    "disasm_audit_libd4_n1024_zvbc": {
        "vclmul_insns": vclmul_vv,
        "vclmulh_insns": vclmulh_vv,
        "vrev8_insns": vrev8_v,
        "vbrev8_insns": vbrev8_v,
        "vsm_insns": vsm_v
    },
    "rate_recovery_bitpack": rr_all,
    "crc24a": crc_all
}

with open("results/k3_bitstream_crc.json", "w") as f:
    json.dump(merged, f, indent=2)

with open("results/k3_bitstream_crc_summary.tsv", "w") as tsv:
    tsv.write("=== (a) Deinterleave + Saturating int8 HARQ + Zvbb Sign-Bit Pack ===\n")
    tsv.write("E\tQm\timpl\tp50_us\tp95_us\tmsoftbits_s\tcycles\n")
    for r in rr_all:
        tsv.write(f"{r['E']}\t{r['Qm']}\t{r['impl']}\t{r['stats']['p50_us']:.3f}\t{r['stats']['p95_us']:.3f}\t{r['msoftbits_per_s']:.1f}\t{r['cycles']:.1f}\n")
    tsv.write("\n=== (b) 3GPP CRC-24A (0x1864CFB, bit-exact vs f64_crc24a_ref_bitwise) ===\n")
    tsv.write("bytes\timpl\tp50_us\tp95_us\tgbps_bits\tGB_per_s\tcyc_per_byte\tcrc_hex\n")
    for r in crc_all:
        tsv.write(f"{r['payload_bytes']}\t{r['impl']}\t{r['stats']['p50_us']:.4f}\t{r['stats']['p95_us']:.4f}\t{r['gbps_bits']:.2f}\t{r['gb_per_s_bytes']:.3f}\t{r['cycles_per_byte']:.4f}\t{r['crc24a_hex']}\n")

print(open("results/k3_bitstream_crc_summary.tsv").read())
PYEOF
