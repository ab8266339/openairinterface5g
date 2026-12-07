<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Tongji OAI WIP Bundle — SpacemiT K3 (A100 VLEN=1024 / TCM / AI-DMA) & Xeon 6 / VRB2

This work-in-progress bundle collects the standalone kernels, OAI integration hooks/bridges, self-tests, and anchor-verified patch scripts corresponding to the five areas discussed for OAI collaboration.

## Directory Map (Mapped to Priorities 1–5)

| Directory | Scope | Key Files |
|---|---|---|
| `01_ldpc_a100_layered/` | **Priority 1 — Layered LDPC on SpacemiT K3 A100 (VLEN=1024, mirrored aligned TCM layout + Z=32 4-CB & Z=64 2-CB packing)** | `d5_ldpc_n1024.c`, `d5_ldpc_vla.c`, `d5_ldpc_scalar.c`, `d5_ldpc_abi.h`, `d5_bench.c`, `test_ldpc_selftest.c` |
| `01b_ldpc_bg2_and_bler20/` | **Priority 1b (F65) — Zero-Spill A100 Layered Mirrored-TCM BG2 Decoder (all 51 3GPP Z + Z=32/64 packing) & 20-Iteration Multi-Segment TB 5-Seed BLER Validation Suite** | `d5_bg2_n1024.c`, `d5_bg2_vla.c`, `d5_bg2_scalar.c`, `f64_3gpp_bg2_tables.h`, `test_bg2_selftest.c`, `test_bg2_oai_xcheck.c`, `bench_bg2.c`, `bler20_a100.c`, `bler20_knopp.c`, `F65_BG2_AND_BLER20_REPORT.md`, `results/*.csv` |
| `01_ldpc_a100_layered/oai_integration/` | OAI AAL/FEC segment hook, early-stop + Zvbb deinterleave/RM kernel (up to 20 iters), aligned rotated-load A/B patch vs. `riscv-k3-port` (`1f4c54df8e`), and earlier flooding RVV patch (incl. BG2) | `f63_ldpc_v1024_fast.{h,c}`, `f63_ldpc_v1024_fast_plan.c`, `f63_aal_fec_hook.inc`, `make_f63_ldpc_seg.py`, `build_knopp_v2.py`, `knopp_driver.c`, `t5q_graph.{h,c}`, `t6z_layout.h`, `data/{5G_bg1.csv,bg1_z384.h}`, `test_f63_fast_selftest.c`, `oai_flooding_rvv_patch/` |
| `02_ai_dma_tcm/` | **Priority 2 — `/dev/ai_dma` ↔ `/dev/tcm` userspace DMA code & stock Bianbu DTB notes** | `dma_tcm.c`, `README.md` |
| `03_planar_bailey_fft/` | **Priority 3 — Planar Bailey FFT in TCM (`N ∈ {1024, 2048, 4096}`, zero `vlseg`/`vrgather`) + OAI `dfts_lib` bridge** | `d2_fft_bailey_n1024.c`, `d2_fft_scalar.c`, `d2_fft_bench.c`, `test_fft_selftest.c`, `oai_dfts_bridge/{f63_fft_bailey.c,f63_fft_bailey_plan.c,f63_bailey_f43_provider.c,f63_dfts_scalar.c,test_f63_fft_bridge_selftest.c}` |
| `04_zvbc_crc24a_and_tcm_cotenancy/` | **Priority 4 — 1024-bit Zvbc CRC-24A + OAI Zbc `crc_byte.c` drop-in + TCM bank partitioning & guarded AI admission** | `crc24a_zvbc/{d4_n1024_zvbc.c,d4_vla.c,d4_zbc.c,oai_zbc_crc_clmul_rv.h,test_crc_selftest.c}`, `tcm_partition_guarded_ai/{mem_topology.c,tcm_verify_x100.c,paced_guard.c,d5_seeded.c,edge_ai_legacy.c,d3_n1024.c}`, `README.md` |
| `05_xeon6_vrb2_oai/` | **Priority 5 — Xeon 6 / VRB2 OAI uplink changes (AVX-512BW LLR scaling, AVX-512-FP16 front-end, VRB2 HW FFT, DMRS-first CE/demod)** | `r261_llr_scale.h`, `test_llr_scale.c`, `r261_fp16_comp.h`, `test_fp16_comp.c`, `radio_fp16.h`, `fp16_fft.c`, `*.inc`, `floor.sh`, `oai_patch_scripts/*.py`, `README.md` |
| Top-level | Shared 3GPP BG1 tables, vector helpers, K3 runtime/TCM helper, and top-level `Makefile` | `Makefile`, `common_oran_vec.h`, `f64_3gpp_bg_tables.h`, `k3_rt.h` |

## Important Scope & Provenance Notes

1. **BG1 vs. BG2 status in Priority 1**:
   - The A100 VLEN=1024 layered mirrored-TCM decoders (`d5_ldpc_n1024.c` and `f63_ldpc_v1024_fast.c`) currently implement **3GPP BG1** across `Z ∈ {32, 64, 128, 224, 288, 352, 384}`, including **Z=32 `K_pack=4`** (4 CBs/vector register) and **Z=64 `K_pack=2`** (2 CBs/vector register), up to 20 iterations with syndrome/CRC early stop.
   - **BG2** is now implemented and live-verified on SpacemiT K3 in `01b_ldpc_bg2_and_bler20/` (`d5_bg2_n1024.c`, 0-spill / 0-vlseg across all 51 3GPP Z + `K_pack=4` Z=32 / `K_pack=2` Z=64, 6.07x–9.56x faster than `1f4c54df8e` on A100 and 2.36x–2.98x faster than X100), alongside the 20-iteration multi-segment TB 5-seed BLER validation report (`F65_BG2_AND_BLER20_REPORT.md`: 343k A100 TBs / 1.316M CBs + 212k Knopp X100 TBs / 632k CBs, 0 defects, +0.71 to +1.23 dB coding gain at `I_max=20`).
2. **OAI base commits**:
   - The aligned rotated-load A/B script (`01_ldpc_a100_layered/oai_integration/build_knopp_v2.py`) targets `riscv-k3-port` snapshot `1f4c54df8e` (`nrLDPC_cnProc_rot.h` SHA-256 `d1218fc36390b6af5dea507690d320d16900093c336c4cbb4c3dafbf78a97ea8`).
   - The `f63_*` OAI hooks and flooding RVV patches were developed against OAI `develop` (`dfb296a`).
   - The Xeon 6 / VRB2 patch scripts (`05_xeon6_vrb2_oai/oai_patch_scripts/`) are anchor-verified against pinned OAI sources (`nrLDPC_coding_aal.c` SHA-256 `ad6a5af2f7f5334f6a016f462bd2999745ea8e5a69ea3fb7348544edbbff38bb`).
3. **`/dev/ai_dma` requires zero kernel or device-tree changes**:
   - On stock Bianbu 4.0.4 (`6.18.3-generic`), `soc/aidma-dev@0` and `soc/hdma0..7` are already enabled (`status = "okay"`). See `02_ai_dma_tcm/README.md` for full ABI, `cbo.flush` coherency, and live hardware interrupt verification details.
4. **Hardcoded board paths in OAI glue scripts**:
   - Standalone kernels and all `Makefile` targets run out-of-the-box anywhere without hardcoded paths.
   - Some board-harness glue scripts (`f63_aal_fec_hook.inc`, `f63_comparison_provider.inc`, `build_knopp_v2.py`, `build_candidate.py`) retain default `/opt/oai/...` or `/root/openairinterface5g` paths from our testbeds; override via environment variables (`F63_FEC_SO`, `F63_FEC_CSV`, `F63_FEC_LEGACY`) or script arguments when integrating into your OAI checkout.
5. **Upstreaming / DCO**:
   - This tarball is a clean WIP snapshot for direct technical inspection and joint alignment. Once we agree on the target OAI branch and PR breakdown, we will submit properly rebased commits with `Signed-off-by:` DCO lines after completing Duranta CLA registration.

## Quick Build & Self-Test

### Option A — Cross-Compile & Verify on x86_64 Linux (GCC >= 14 + QEMU >= 9)

```bash
# 1. Build all RISC-V K3 kernels, OAI bridges, DMA tool, and TCM harnesses
make CROSS_COMPILE=riscv64-linux-gnu- k3-build

# 2. Disassembly audit (verifies 0 vlseg/vrgather, >0 cbo.flush/vclmul/vclmulh/vbrev8)
make CROSS_COMPILE=riscv64-linux-gnu- disasm-audit

# 3. Execute all 5 RISC-V VLEN=1024 + Zba/Zbb/Zbc/Zbs/Zvbb/Zvbc self-tests in QEMU
make CROSS_COMPILE=riscv64-linux-gnu- \
  QEMU_RVV1024="qemu-riscv64 -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=1024,zba=true,zbb=true,zbc=true,zbs=true,zvbb=true,zvbc=true" \
  k3-test

# 4. Run x86_64 AVX-512 LLR scaling bit-exact test + AVX-512-FP16 comp compile/disasm
make x86-test

# 5. Syntax-check all Python OAI patch scripts
make py-check
```

### Option B — Native Build & Self-Test on SpacemiT K3

```bash
make k3-build
make disasm-audit
# Bind shell to an A100 core (VLEN=1024) before running the VLEN=1024 self-tests:
echo $$ > /proc/set_ai_thread
taskset -c 8 make k3-test
```

## Verification Summary (Pre-Release Check)

Verified from a clean extraction of this tarball using Debian Trixie `riscv64-linux-gnu-gcc 14.2.0`, `qemu-riscv64 10.0.13` (`vlen=1024,zba,zbb,zbc,zbs,zvbb,zvbc`), and native `x86_64` `gcc 14.2.0` (AMD Zen4 AVX-512):

| Test Suite | Coverage | Result |
|---|---|---|
| `01_ldpc_a100_layered/test_ldpc_selftest` | 45 1-CB cases (`Z∈{32,64,128,224,384}`, `I∈{5,10,20}`), 6×4-CB (`Z=32 K_pack=4`), 6×2-CB (`Z=64 K_pack=2`); bit-exact N1024 == VLA == Scalar, 0 syndrome, 0 bit errors | **PASS** |
| `01_ldpc_a100_layered/oai_integration/test_f63_fast_selftest` | `t5q_graph_load` + `f63_ldpc_v1024_fast` across `Z∈{224,288,352,384}` (early stop up to 20 iters, `decode_oai_cb`, sentinels) + `f63_ldpc_v1024_deinterleave_rm` (`Qm∈{2,4,6,8}`, `clear∈{1,0}`) | **PASS** |
| `02_ai_dma_tcm/dma_tcm` | Cross-compiled `-march=rv64gc_zicbom`, `cbo.flush` verified in disasm; 198 bidirectional transfers (0 errors, +198 IRQ) previously verified on live K3 Bianbu 4.0.4 | **BUILD + DISASM PASS** (live HW prev. verified) |
| `03_planar_bailey_fft/test_fft_selftest` | `N∈{1024,2048,4096}`, `sign∈{-1,+1}`, single-sym vs FP64 (SNR 78.24–78.32 dB, max 0–1 LSB) + 14-sym slot vs scalar (max 1 LSB), 0 `vlseg`, 0 `vrgather` | **PASS** |
| `03_planar_bailey_fft/oai_dfts_bridge/test_f63_fft_bridge_selftest` | `f43_dft` Bailey provider vs `f63_dfts_scalar.c` for `N∈{1024,2048}`, `sign∈{-1,+1}` (SNR 86.43–89.76 dB, max 1 LSB) | **PASS** |
| `04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/test_crc_selftest` | 26 lengths (0..8448 B) Zvbc 128B/256B == VLA == Zbc == Scalar == 3GPP `0x1864CFB` + zero-remainder; 6 `Qm={2,4,6}` RR+Zvbb bit-pack cases; OAI Zbc header (15 bit-lengths × 4 polys, 0 Barrett fallbacks) | **PASS** |
| `04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/` | `libd3_n1024.so`, `edge_ai_legacy.o` (Zvfh FP16), `paced_guard`, `mem_topology`, `tcm_verify_x100` | **BUILD PASS** (live K3 TCM required to run) |
| `05_xeon6_vrb2_oai/test_llr_scale` | 10,000 randomized cases (127,153,208 LLRs) AVX-512BW vs OAI SSE4.1 `llr_scaling`, bit-exact | **PASS** (native AVX-512) |
| `05_xeon6_vrb2_oai/test_fp16_comp` | Compiled `-mavx512fp16`, `vfcmulcph` verified in disasm (requires Xeon 4/5/6 host to execute natively) | **BUILD + DISASM PASS** |
| `make py-check` | `python3 -m py_compile` on all 22 Python OAI patch scripts | **PASS** |
