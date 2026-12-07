<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# SpacemiT K3 A100 Layered Mirrored-TCM BG2 Decoder & 20-Iteration Multi-Segment TB BLER Validation Report (F65)

- **Date**: 2026-12-03
- **Live Silicon Target**: `k3` (`SpacemiT K3`, `Linux 6.18.3-generic #1.0.5.4 SMP PREEMPT_DYNAMIC riscv64`, `gcc (Bianbu 15.2.0-16ubuntu1bb5) 15.2.0`)
  - **A100 cluster**: cores `8..15`, RVV 1.0 `VLEN=1024` (`vlenb=128`), `Zvbb`/`Zvbc`, 8 × 384 KiB core-local `/dev/tcm` slices (`core 8+k → block k`, ~45 GB/s local vs ~0.4 GB/s remote).
  - **X100 cluster**: cores `0..7`, RVV 1.0 `VLEN=256` (`vlenb=32`), DRAM/cache only (never touches `/dev/tcm`).
- **Source & Raw Data Archive**:
  - Repository path: `tools/spacemit_k3/01b_ldpc_bg2_and_bler20/`
  - BG1 reference path: `tools/spacemit_k3/01_ldpc_a100_layered/`
  - OAI baseline commit: `riscv-k3-port` (`1f4c54df8e`)

---

## 1. Executive Summary

Both remaining technical items for the OAI / Raymond Knopp collaboration have been implemented and verified end-to-end on live SpacemiT K3 silicon:

1. **Zero-Spill A100 Layered Mirrored-TCM BG2 Decoder (`libd5_bg2_n1024.so`)**:
   - Exact 3GPP TS 38.212 Table 5.3.2-3 BG2 (`42×52`, 197 edges, row degrees `{3,4,5,6,8,10}`), generated from and cross-verified against OAI's official `nrLDPC_lut.h` across all 51 lifting sizes (`Z = 2..384`, `i_LS = 0..7`) and validated directly on OAI's official `nrLDPC_encoder` fixtures (`knopp_bg2_seed7_3.bin`, `knopp_bg2_seed7_6.bin`, **0/256 errors**).
   - **Disassembly audit (`objdump -d`)**: **`0` `vlseg/vsseg`**, **`0` `vs[1248]r.v` vector spills**, **`0` `vl[1248]r.v` fills**, `7` Zvbb `vbrev8.v` bit-packing instructions.
   - **TCM footprint at `Z=384`**: **160,000 B (156.25 KiB)** — fits in **<41%** of a single 384 KiB A100 TCM slice.
   - **Live K3 latency (`Z=384`, 1-CB)**: `224.7 / 353.0 / 867.1 µs/CB` at fixed `I = 5 / 8 / 20` (**1.62–1.64×** vs A100 DRAM, **2.01–2.03×** vs X100 VLA), and **`103.7 µs/CB` (37.0 Mbps/core)** with early stop (`2` iters).
   - **Sub-tile Multi-CB Packing (`K_pack=4` at `Z=32`, `K_pack=2` at `Z=64`)**: `21.36 / 33.12 / 80.66 µs/CB` (`Z=32, K_pack=4`, **4.21–4.30×** vs A100 1-CB, **1.91–1.96×** vs X100 VLA) and `41.69 / 65.54 / 160.83 µs/CB` (`Z=64, K_pack=2`, **2.13×** vs A100 1-CB, **1.85–1.86×** vs X100 VLA).
   - **Direct head-to-head on OAI's official `knopp_bg2_seed7_{3,6}.bin` (`Z=384, R=1/5`, 0% BLER)**: **189.0 µs/CB** (3 dB) and **103.5 µs/CB** (6 dB) on A100 TCM — **6.07×–9.56× faster** than Knopp `1f4c54df8e` on A100 (`1147.5 / 988.2 µs/CB`) and **2.36×–2.98× faster** than Knopp `1f4c54df8e` on X100 (`445.8 / 308.5 µs/CB`).

2. **20-Iteration Multi-Segment TB Multi-Seed BLER Sweep on Live K3 Silicon**:
   - Full 3GPP TS 38.212 transport-block chain (**TB CRC-24A `0x1864CFB` → CB segmentation `C ∈ {1,4,8}` + CB CRC-24B `0x1800063` + filler bits → 3GPP BG1/BG2 encoding → puncturing/rate-matching → Box-Muller AWGN + exact OAI `quantize8bit(sigma/16, y)`**) across **5 independent seeds × 200 TBs = 1,000 TBs per SNR point**.
   - **Total live-silicon volume**: **343,000 TBs / 1,316,000 CBs** on A100 TCM Layered (9 cases) + **212,000 TBs / 632,000 CBs** on Raymond Knopp `1f4c54df8e` (`knopp_orig.o` on X100, 6 head-to-head `Z=384` cases on bit-for-bit identical AWGN samples) = **555,000 TBs / 1,948,000 CBs**.
   - **Zero corner-case defects across all 1.316M A100 CBs**:
     - `fp_syn = 0` (undetected zero-syndrome wrong codewords)
     - `fp_crc = 0` (false-positive TB CRC-24A + CB CRC-24B)
     - `scalar_mismatch = 0` (100% bit-exact A100 TCM vs scalar layered at `I_max = 20`)
     - `sent_err = 0`, `mir_err = 0` (zero sentinel or 2Z mirror corruption)
     - **0 monotonicity violations** (`I = 5 → 8 → 10 → 20`)
     - **0 differences between `I=20 early_stop=1` and `I=20 early_stop=0`** across all 42 audited SNR points (**42,000 TBs / 184,000 CBs**): zero high-iteration oscillation or `int16`/`int8` saturation collapse.
   - **Coding gain vs OAI / Knopp `1f4c54df8e` at `I_max = 20`**: **`+0.71 to +1.23 dB`** at 10% and 1% TB-BLER across all 6 head-to-head BG1 and BG2 cases (`Z=384`, `R=1/3, 2/3, 1/5`), with **~1.7×–2.0× fewer average iterations** in the waterfall and error-free region.

---

## 2. Task A — A100 Layered Mirrored-TCM BG2 Verification & Benchmarks

### 2.1 Correctness & Disassembly Audit (`k3`, A100 CPU 8, GCC 15.2.0)

| Check | Scope | Result |
|---|---|---|
| Table & encoder verification (`test_bg2_selftest`) | All 51 3GPP Z values (`Z=2..384`, `i_LS=0..7`) vs OAI `nrLDPC_lut.h` | **PASS** (0 syndrome on all 51 Z) |
| 1-CB bit-exactness (`N1024 == VLA == Scalar`) | 16 Z values (`14,15,20,32,48,64,96,128,192,224,240,256,288,320,352,384`) × `I={5,10,20}` × `es={0,1}` + heavy-noise non-converging `I=20` stress | **PASS** (192 + 32 stress cases; exact `L[]`, `R[]`, packed bytes, `iters_used`, sentinels & mirrors) |
| Shortened BG2 (`Kb ∈ {6,8,9,10}`) | Filler columns `+127`, punctured cols `0..1 = 0`, `I_max=20, es=1` | **PASS** (4/4 cases, 0 bit errors, bit-exact) |
| Sub-tile Multi-CB Packing (`K_pack=4 Z=32`, `K_pack=2 Z=64`) | 36 batches (108 independent CBs), `I={5,10,20}`, `es={0,1}` with heterogeneous CB noise | **PASS** (exact per-lane `L[]` & packed bytes vs scalar, 0 syndrome, sentinels & mirrors intact) |
| OAI `nrLDPC_encoder` bitstream cross-check (`test_bg2_oai_xcheck`) | `knopp_bg2_seed7_3.bin` (3 dB, 256 CBs) & `knopp_bg2_seed7_6.bin` (6 dB, 256 CBs) | **PASS** (0/256 errors at `I_max=5,8,20`, MSB-first byte order matches OAI directly) |
| Disassembly audit (`libd5_bg2_n1024.so`) | `objdump -d` on final `noinline`-chunk build | **`0` `vlseg/vsseg`, `0` `vs[1248]r.v`, `0` `vl[1248]r.v`, `7` `vbrev8.v`** |

> **Spill-Elimination Note**: Initial `always_inline` compilation of `bg2_chunk*` caused GCC 15.2 to hoist `vmv` constants outside the 42-row switch and emit 24 `vs[1248]r.v` spills + 48 `vl[1248]r.v` fills (`246.4 µs/CB` at `Z=384, I=5`). Switching `BG2_DEF_CHUNK` to `static __attribute__((noinline))` eliminated all spills (`24 → 0`) and fills (`48 → 0`), reducing `Z=384, I=5` A100 TCM latency from `246.41 µs` to **`224.66 µs`** (-8.8%) and `Z=384, I=20` from `971.47 µs` to **`867.05 µs`** (-10.7%).

### 2.2 Live K3 BG2 Latency & Throughput (`bench_bg2`, warmup=50, trials=200/100, 0% BLER)

Raw CSVs: [bg2_a100_tcm.csv](results/bg2_a100_tcm.csv), [bg2_a100_dram.csv](results/bg2_a100_dram.csv), [bg2_x100_vla.csv](results/bg2_x100_vla.csv).

| Config (`Z`, Mode) | Work (B) | `I` | `es` | A100 TCM p50 (µs/CB) | A100 DRAM p50 (µs/CB) | X100 VLA p50 (µs/CB) | TCM vs DRAM | TCM vs X100 | Packing vs A100 1-CB | A100 TCM Info (Mbps/core) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Z=32`, 1-CB | 17,408 | 5 | 0 | 90.00 | 114.16 | 40.71 | 1.27× | 0.45× | 1.00× | 3.6 |
| **`Z=32`, `K_pack=4`** | **56,320** | **5** | **0** | **21.36** | **28.16** | 40.71 (1-CB) | **1.32×** | **1.91×** | **4.21×** | **15.0** |
| **`Z=32`, `K_pack=4`** | **56,320** | **8** | **0** | **33.12** | **44.01** | 64.16 (1-CB) | **1.33×** | **1.94×** | **4.27×** | **9.7** |
| **`Z=32`, `K_pack=4`** | **56,320** | **20** | **0** | **80.66** | **107.84** | 158.25 (1-CB) | **1.34×** | **1.96×** | **4.30×** | **4.0** |
| **`Z=32`, `K_pack=4`** | **56,320** | **20** | **1** | **9.99** (2 it) | **13.76** | 10.08 (1 it) | **1.38×** | 1.01× | **2.40×** | **32.0** |
| `Z=64`, 1-CB | 30,464 | 5 | 0 | 88.95 | 116.87 | 77.41 | 1.31× | 0.87× | 1.00× | 7.2 |
| **`Z=64`, `K_pack=2`** | **56,320** | **5** | **0** | **41.69** | **62.27** | 77.41 (1-CB) | **1.49×** | **1.86×** | **2.13×** | **15.3** |
| **`Z=64`, `K_pack=2`** | **56,320** | **8** | **0** | **65.54** | **98.18** | 121.37 (1-CB) | **1.50×** | **1.85×** | **2.13×** | **9.8** |
| **`Z=64`, `K_pack=2`** | **56,320** | **20** | **0** | **160.83** | **242.82** | 298.45 (1-CB) | **1.51×** | **1.86×** | **2.13×** | **4.0** |
| `Z=128`, 1-CB | 56,320 | 5 | 0 | 83.66 | 132.75 | 154.20 | 1.59× | 1.84× | — | 15.3 |
| `Z=224`, 1-CB | 95,232 | 5 | 0 | 157.70 | 241.49 | 269.95 | 1.53× | 1.71× | — | 14.2 |
| `Z=256`, 1-CB | 108,160 | 5 | 0 | 153.54 | 248.82 | 310.45 | 1.62× | 2.02× | — | 16.7 |
| `Z=352`, 1-CB | 147,072 | 5 | 0 | 228.20 | 356.32 | 417.24 | 1.56× | 1.83× | — | 15.4 |
| **`Z=384`, 1-CB** | **160,000** | **5** | **0** | **224.66** | **364.53** | **456.32** | **1.62×** | **2.03×** | — | **17.1** |
| **`Z=384`, 1-CB** | **160,000** | **8** | **0** | **353.03** | **576.73** | **711.02** | **1.63×** | **2.01×** | — | **10.9** |
| **`Z=384`, 1-CB** | **160,000** | **20** | **0** | **867.05** | **1425.12** | **1739.65** | **1.64×** | **2.01×** | — | **4.4** |
| **`Z=384`, 1-CB** | **160,000** | **20** | **1** | **103.66** (2 it) | **179.95** | **210.95** | **1.74×** | **2.03×** | — | **37.0** |

### 2.3 Direct Comparison on Official OAI BG2 Fixtures (`Z=384, R=1/5`)

Same OAI-generated fixtures (`knopp_bg2_seed7_3.bin` & `knopp_bg2_seed7_6.bin`, 256 CBs; Knopp baseline measured 2026-11-21 in `k3_vs_knopp_ldpc_20261121.json` over 240 post-warmup CBs):

| Fixture | Implementation | Core / Memory | `I_max` | BLER | Avg Iters | p50 (µs/CB) | p99 (µs/CB) | Speedup vs Knopp |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `knopp_bg2_seed7_3.bin` (3 dB) | Knopp `1f4c54df8e` (`knopp_original`) | A100 cpu8 | 4 | 94.17% (226/240) | 4.00 | 1020.25 | 1049.42 | (invalid: BLER>0) |
| `knopp_bg2_seed7_3.bin` (3 dB) | Knopp `1f4c54df8e` (`knopp_original`) | A100 cpu8 | 8 | **0.00%** (0/240) | ~6.14 | 1147.50 | 1220.71 | 1.00× (A100 ref) |
| `knopp_bg2_seed7_3.bin` (3 dB) | Knopp `1f4c54df8e` (`knopp_original`) | X100 cpu4 | 8 | **0.00%** (0/240) | ~6.14 | 445.79 | 514.46 | 1.00× (X100 ref) |
| `knopp_bg2_seed7_3.bin` (3 dB) | **Ours `d5_bg2_n1024` (0-spill, `es=1`)** | **A100 cpu8 TCM** | **5 / 8 / 20** | **0.00%** (0/256) | **4.05** | **188.99** | **237.74** | **6.07× vs A100 / 2.36× vs X100** |
| `knopp_bg2_seed7_6.bin` (6 dB) | Knopp `1f4c54df8e` (`knopp_original`) | A100 cpu8 | 8 | **0.00%** (0/240) | ~3.17 | 988.17 | 1057.25 | 1.00× (A100 ref) |
| `knopp_bg2_seed7_6.bin` (6 dB) | Knopp `1f4c54df8e` (`knopp_original`) | X100 cpu4 | 8 | **0.00%** (0/240) | ~3.17 | 308.54 | 362.62 | 1.00× (X100 ref) |
| `knopp_bg2_seed7_6.bin` (6 dB) | **Ours `d5_bg2_n1024` (0-spill, `es=1`)** | **A100 cpu8 TCM** | **4 / 5 / 8 / 20** | **0.00%** (0/256) | **2.40** | **103.45** | **169.79** | **9.56× vs A100 / 2.98× vs X100** |

---

## 3. Task B — 20-Iteration Multi-Segment TB Multi-Seed BLER Sweep on Live K3

Raw CSVs: [bler20_a100_summary.csv](results/bler20_a100_summary.csv), [bler20_a100_per_seed.csv](results/bler20_a100_per_seed.csv), [bler20_knopp_summary.csv](results/bler20_knopp_summary.csv), [bler20_knopp_per_seed.csv](results/bler20_knopp_per_seed.csv).

### 3.1 Global Integrity & High-Iteration Corner-Case Audit

| Decoder Suite | Cases | Configs | Total TBs | Total CBs | `fp_syn` | `fp_crc` | `scalar_mismatch` (`I=20`) | `sent_err` | `mir_err` | `I=5→20` Mono Violations | `I=20` `es=1` vs `es=0` Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A100 TCM Layered (`f63` + `d5_kp4` + `d5_bg2`)** | 9 | 343 | **343,000** | **1,316,000** | **0** | **0** | **0** | **0** | **0** | **0** | **0** (across 42 SNR pts / 42,000 TBs) |
| **Knopp `1f4c54df8e` (`knopp_orig.o`, X100)** | 6 | 212 | **212,000** | **632,000** | — | **0** | — | — | — | **0** | — |

### 3.2 Coding Gain Summary: Interpolated $E_b/N_0$ at 10% and 1% TB-BLER

Both decoders evaluated on **identical deterministic multi-seed AWGN samples** (5 seeds × 200 TBs = 1,000 TBs/SNR):

| Case | $I_{\max}$ | A100 Layered @10% | A100 Layered @1% | Knopp `1f4c54df8e` @10% | Knopp `1f4c54df8e` @1% | Layered Gain @10% | Layered Gain @1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BG1_Z384_R13_C1` | 8 | 1.05 dB | 1.23 dB | 2.41 dB | 2.49 dB | **+1.36 dB** | **+1.26 dB** |
| `BG1_Z384_R13_C1` | 20 | **0.61 dB** | **0.75 dB** | 1.56 dB | 1.66 dB | **+0.95 dB** | **+0.91 dB** |
| `BG1_Z384_R13_C4` (`F=48`) | 8 | 1.18 dB | 1.24 dB | 2.16 dB | 2.33 dB | **+0.99 dB** | **+1.09 dB** |
| `BG1_Z384_R13_C4` (`F=48`) | 20 | **0.68 dB** | **0.94 dB** | 1.62 dB | 1.77 dB | **+0.95 dB** | **+0.84 dB** |
| `BG1_Z384_R13_C8` (`C=8`, 67 kb) | 8 / 10 / 20 | 1.08 / 0.91 / <0.75 dB | 1.18 / 1.16 / **0.97 dB** | — | — | — | — |
| `BG1_Z384_R23_C4` (`R=2/3, F=48`) | 8 | 2.38 dB | 2.49 dB | 3.20 dB | 3.40 dB | **+0.82 dB** | **+0.91 dB** |
| `BG1_Z384_R23_C4` (`R=2/3, F=48`) | 20 | **1.82 dB** | **1.91 dB** | 2.61 dB | 2.72 dB | **+0.78 dB** | **+0.81 dB** |
| `BG2_Z384_R15_C1` | 8 | 1.25 dB | 1.48 dB | 2.32 dB | 2.48 dB | **+1.07 dB** | **+1.01 dB** |
| `BG2_Z384_R15_C1` | 20 | **0.35 dB** | **0.57 dB** | 1.17 dB | 1.37 dB | **+0.82 dB** | **+0.79 dB** |
| `BG2_Z384_R15_C4` (`F=48`) | 8 | 1.41 dB | 1.49 dB | 2.17 dB | 2.36 dB | **+0.75 dB** | **+0.87 dB** |
| `BG2_Z384_R15_C4` (`F=48`) | 20 | **0.45 dB** | **0.71 dB** | 1.21 dB | 1.42 dB | **+0.76 dB** | **+0.71 dB** |
| `BG2_Z384_R13_C4` (`R=1/3, F=48`) | 10 | 1.15 dB | 1.38 dB | 2.37 dB | 2.49 dB | **+1.22 dB** | **+1.11 dB** |
| `BG2_Z384_R13_C4` (`R=1/3, F=48`) | 20 | **0.67 dB** | **0.93 dB** | 1.90 dB | 1.99 dB | **+1.23 dB** | **+1.06 dB** |
| `BG2_Z32_KP4_C4` (`K_pack=4`) | 5 / 10 / 20 | 2.30 / 1.41 / **1.11 dB** | 2.88 / 1.77 / **1.62 dB** | — | — | — | — |
| `BG1_Z32_KP4_C4` (`K_pack=4`) | 5 / 10 / 20 | 2.19 / 1.45 / **1.15 dB** | 2.58 / 1.74 / **1.45 dB** | — | — | — | — |

### 3.3 Key Multi-Segment Waterfall Curves (`I_max = 20`, 5 Seeds × 200 TBs = 1,000 TBs/pt)

#### A. `BG1_Z384_R13_C4` (4 CBs/TB, CRC-24A + 4×CRC-24B, $F=48$)

| $E_b/N_0$ (dB) | A100 $I=5$ | A100 $I=8$ | A100 $I=10$ | A100 $I=20$ (`es=1` / `es=0`, seed sd) | A100 avg it / p50 (µs/CB) | Knopp $I=8$ | Knopp $I=20$ | Knopp avg it / X100 p50 (µs/CB) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0.50 | 1.0000 | 1.0000 | 1.0000 | **0.9830** / 0.9830 (sd=0.0091) | 19.07 / 1863.7 | 1.0000 | 1.0000 | 20.00 / 2080.0 |
| 0.75 | 1.0000 | 1.0000 | 0.9320 | **0.0390** / 0.0390 (sd=0.0204) | 12.56 / 1168.3 | 1.0000 | 1.0000 | 20.00 / 1960.6 |
| 1.00 | 1.0000 | 0.3510 | 0.0110 | **0.0000** / 0.0000 | 8.94 / 870.1 | 1.0000 | 1.0000 | 20.00 / 1950.1 |
| 1.25 | 0.9910 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 7.24 / 696.1 | 1.0000 | 1.0000 | 20.00 / 1962.7 |
| 1.50 | 0.1200 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 6.17 / 607.6 | 1.0000 | 0.8890 | 18.23 / 1810.0 |
| 1.75 | 0.0010 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 5.40 / 512.0 | 1.0000 | 0.0110 | 12.49 / 1290.8 |
| 2.00 | 0.0000 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 4.96 / **505.6** | 0.9520 | 0.0000 | 9.86 / 1072.5 |
| 2.50 | 0.0000 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 4.07 / **410.9** | 0.0010 | 0.0000 | 7.35 / 854.9 |
| 3.00 | 0.0000 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 3.59 / **404.7** | 0.0000 | 0.0000 | 6.04 / 773.3 |

#### B. `BG1_Z384_R13_C8` (8 CBs/TB = 67.4 kb TB, CRC-24A + 8×CRC-24B)

| $E_b/N_0$ (dB) | A100 $I=5$ | A100 $I=8$ | A100 $I=10$ | A100 $I=20$ (`es=1` / `es=0`, seed sd) | Emp CB-BLER (`I=20`) | Pred $1-(1-p)^8$ | avg it / p50 (µs/CB) |
|---:|---:|---:|---:|---|---:|---:|---:|
| 0.75 | 1.0000 | 1.0000 | 0.9940 | **0.0730** / 0.0730 (sd=0.0045) | 0.0092 | 0.0716 | 12.52 / 1154.8 |
| 1.00 | 1.0000 | 0.5400 | 0.0270 | **0.0000** / 0.0000 | 0.0000 | 0.0000 | 8.93 / 868.6 |
| 1.25 | 1.0000 | 0.0020 | 0.0000 | **0.0000** / 0.0000 | 0.0000 | 0.0000 | 7.23 / 692.0 |
| 1.50 | 0.1710 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 0.0000 | 0.0000 | 6.16 / 595.6 |
| 2.00 | 0.0000 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 0.0000 | 0.0000 | 4.94 / 503.3 |
| 3.00 | 0.0000 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 0.0000 | 0.0000 | 3.57 / 404.1 |

#### C. `BG2_Z384_R15_C4` (4 CBs/TB, CRC-24A + 4×CRC-24B, $F=48$)

| $E_b/N_0$ (dB) | A100 $I=5$ | A100 $I=8$ | A100 $I=10$ | A100 $I=20$ (`es=1` / `es=0`, seed sd) | A100 avg it / p50 (µs/CB) | Knopp $I=8$ | Knopp $I=20$ | Knopp avg it / X100 p50 (µs/CB) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0.25 | 1.0000 | 1.0000 | 1.0000 | **0.8510** / 0.8510 (sd=0.0207) | 17.78 / 835.9 | 1.0000 | 1.0000 | 20.00 / 1144.3 |
| 0.50 | 1.0000 | 1.0000 | 0.9990 | **0.0560** / 0.0560 (sd=0.0349) | 13.11 / 578.1 | 1.0000 | 1.0000 | 20.00 / 1146.0 |
| 0.75 | 1.0000 | 0.9980 | 0.5600 | **0.0000** / 0.0000 | 10.09 / 450.8 | 1.0000 | 1.0000 | 20.00 / 1184.5 |
| 1.00 | 1.0000 | 0.5780 | 0.0120 | **0.0000** / 0.0000 | 8.38 / 368.6 | 1.0000 | 0.9990 | 19.75 / 1130.8 |
| 1.50 | 1.0000 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 6.48 / **291.8** | 1.0000 | 0.0040 | 12.94 / 777.0 |
| 2.00 | 0.3010 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 5.31 / **237.4** | 0.7170 | 0.0000 | 9.22 / 621.1 |
| 2.50 | 0.0000 | 0.0000 | 0.0000 | **0.0000** / 0.0000 | 4.65 / **234.0** | 0.0020 | 0.0000 | 7.33 / 536.8 |

#### D. High-Rate Truncated-Parity Cases (`BG1_Z384_R23_C4` & `BG2_Z384_R13_C4`) & Engineering Note

- **`BG1_Z384_R23_C4` (`I=20`)**: A100 TCM achieves `TB_BLER = 0.0010` at `2.00 dB` and `0.0000` at `2.25 dB` (`+0.81 dB` gain over Knopp `oaiR=23`, which drops to `0.0060` at `2.75 dB` and `0.0000` at `3.00 dB`).
  - *Latency engineering note*: Because Knopp `oaiR=23` executes only the 13 active parity rows (`318.4–461.8 µs/CB` at `3.0–4.0 dB` on X100), while our current `f63` kernel still loops over all 46 rows (`407.2–506.1 µs/CB` on A100 TCM), adding an `n_rows_active` parameter to our layered kernels is a clean next optimization (~2.5–3× high-rate speedup with zero BLER change).
- **`BG2_Z384_R13_C4` (`I=20`)**: A100 TCM reaches `0.0000` TB-BLER at `1.00 dB` (`+1.06 dB` gain over Knopp `oaiR=13` at `2.00 dB`), and at `2.00–2.50 dB` (both 0% BLER) is **1.40× faster** than Knopp X100 (`277.9 / 234.5 µs` vs `389.1 / 330.4 µs`) even before active-row truncation (`42 → 18` rows).

#### E. Sub-Tile Multi-CB Packed Multi-Segment TBs (`BG2_Z32_KP4_C4` & `BG1_Z32_KP4_C4`)

- Both `BG2_Z32_KP4_C4` (`I=20 es=1` and `es=0`, `p50 = 19.1–47.1 µs/CB` amortized!) and `BG1_Z32_KP4_C4` (`I=20`, `p50 = 155.1 µs/CB` amortized) show **0 scalar discrepancies**, **0 cross-CB leakage**, and exact theoretical `TB_BLER ≈ 1 - (1 - CB_BLER)^4` scaling across all 1,000 TBs × 5 seeds!

---

## 4. Hardware Topology Finding Confirmed During Multi-Core Execution

During multi-core A100 sweep execution on live K3 silicon, assigning worker thread on A100 core `8 + k` to a non-local `/dev/tcm` block (e.g., core 10 touching block 1 instead of block 2) caused a **~31× latency cliff** (`57.9 ms/CB` vs `1.87 ms/CB` at BG1 `Z=384, I=20`), directly reproducing K3's documented `0.4 GB/s` remote-TCM vs `45 GB/s` local-TCM topology (`core_mem.c`). Enforcing strict `slice = cpu - 8` core-local TCM binding restored full `45 GB/s` performance across 5 concurrent A100 workers (`cpu 8, 10, 12, 14, 9`) with zero contention.

---

## 5. Reproducibility Artifacts

All sources, build rules, and raw live-K3 measurements are included in `tools/spacemit_k3/01b_ldpc_bg2_and_bler20/`:

- BG2 implementation: `gen_bg2_tables.py`, `f64_3gpp_bg2_tables.h`, `d5_bg2_abi.h`, `d5_bg2_scalar.c`, `d5_bg2_vla.c`, `d5_bg2_n1024.c`, `test_bg2_selftest.c`, `test_bg2_oai_xcheck.c`, `bench_bg2.c`, `Makefile`
- 20-iter multi-segment BLER suite: `bler20_common.h`, `bler20_a100.c`, `bler20_knopp.c`
- Raw live K3 CSVs & logs (`results/`): `bg2_a100_tcm.csv`, `bg2_a100_dram.csv`, `bg2_x100_vla.csv`, `bler20_a100_summary.csv`, `bler20_a100_per_seed.csv`, `bler20_a100.log`, `bler20_knopp_summary.csv`, `bler20_knopp_per_seed.csv`, `bler20_knopp.log`
