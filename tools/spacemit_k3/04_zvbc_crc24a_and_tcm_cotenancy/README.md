<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# 04 — 1024-bit Zvbc CRC-24A + TCM Bank Partitioning & Guarded AI Admission

## A. `crc24a_zvbc/` — Carryless CRC-24A & Zvbb Bitstream Kernels

- `d4_n1024_zvbc.c`: 1024-bit RVV Zvbc (`vclmul`/`vclmulh`) 128 B and 256 B parallel folding for 3GPP TS 38.212 CRC-24A (`0x1864CFB`), plus Zvbb (`vbrev8`) rate-recovery deinterleave + saturating HARQ combine + MSB-first bit-packing (`Qm ∈ {2, 4, 6}`).
- `d4_vla.c`: Vector-length-agnostic Zvbc/Zvbb equivalent (runs on both X100 VLEN=256 and A100 VLEN=1024).
- `d4_zbc.c`: Scalar 64-bit Zbc (`clmul`/`clmulh`) CRC-24A folding.
- `oai_zbc_crc_clmul_rv.h`: Drop-in scalar Zbc replacement for OAI `openair1/PHY/CODING/crc_byte.c` (`crc24a_clmul`, `crc24b_clmul`, `crc24c_clmul`, `crc16_clmul`) with runtime Barrett fold-identity self-check and arbitrary bit-length support.
- `test_crc_selftest.c`: Verifies all 26 byte lengths (0..8448 B) + zero-remainder append, `Qm={2,4,6}` rate-recovery + bit-packing, and `oai_zbc_crc_clmul_rv.h` across 15 bit-lengths × 4 polynomials with 0 Barrett fallbacks.

## B. `tcm_partition_guarded_ai/` — TCM Bank Topology & Guarded Slot-Slack Co-Tenancy

- `mem_topology.c` & `tcm_verify_x100.c`: Empirically maps SpacemiT K3's 3 MiB `/dev/tcm` (8 × 384 KiB slices paired across the four A100 dual-core groups `{8,9}`, `{10,11}`, `{12,13}`, `{14,15}`) and verifies X100 vs. A100 visibility/latency.
- `paced_guard.c` (+ `d5_seeded.c`, `edge_ai_legacy.c`, `d3_n1024.c`, `d3_scalar.c`): 20,000-slot paced 500 µs slot-slack co-tenancy harness that pins RAN PHY workers and guarded FP16 edge-AI micro-kernels (`gemv_m1_fp16`, `non_gemm_edge_slm_stages`, `dapp_scheduler_actor_fp16`) to non-overlapping TCM slices, admitting AI work only while remaining slot slack exceeds the configured guard window.
- `make_phy_ablation.py`: Generates the ablation variant of `d5_seeded.c` for PHY/AI interference sweeps.

### Measurement Note on `paced_guard.c`

In `paced_guard.c`, `max_block` (`max_block_ns` in output) records the call-to-return wall-clock duration of each admitted AI micro-kernel chunk (bounded to ~3.75 µs on K3), rather than an asynchronous post-write DMA drain window. When integrating with `/dev/ai_dma`, guard windows should budget the kernel duration plus the DMA completion margin.
