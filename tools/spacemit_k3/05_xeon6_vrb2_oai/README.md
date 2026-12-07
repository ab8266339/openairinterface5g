<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# 05 — Xeon 6 / VRB2 OAI Uplink PHY & AAL Changes

## 1. Standalone Verified Kernels (Compile & Self-Test Included)

- `r261_llr_scale.h` + `test_llr_scale.c`:
  - AVX-512BW vectorized replacement for OAI `llr_scaling()` in `openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_aal/nrLDPC_coding_aal.c` (addresses the ~22 µs host-side LLR scaling bottleneck before VRB2 enqueue).
  - Self-test compares 10,000 randomized cases (127,153,208 LLR elements) bit-for-bit against OAI's SSE4.1 `llr_scaling()` implementation.
- `r261_fp16_comp.h` + `test_fp16_comp.c`:
  - AVX-512-FP16 complex conjugate channel compensation (`_mm512_fcmul_pch` / `vfcmulcph`) drop-in helper for `openair1/PHY/nr_phy_common/src/nr_channel_compensation.c`.
  - Note: requires an AVX-512-FP16 capable host (e.g., Xeon 4/5/6 Sapphire/Emerald/Granite Rapids) to execute natively; compiled and verified to emit `vfcmulcph` on GCC 14.

## 2. OAI Uplink Front-End, VRB2 Hardware FFT, DMRS-First & AAL Patch Stack

All `.inc` headers and `oai_patch_scripts/*.py` were built as non-destructive anchor-verified patchers against a pinned OAI tree (with `nrLDPC_coding_aal.c` SHA-256 `ad6a5af2f7f5334f6a016f462bd2999745ea8e5a69ea3fb7348544edbbff38bb`):

| Component | Files | Target OAI Area |
|---|---|---|
| FP16 RX front-end & symbols | `radio_fp16.h`, `fp16_fft.c`, `fp16_chest.inc`, `fp16_symbols.inc`, `tile.inc`, `oai_patch_scripts/integrate.py` | `ulsim.c`, `nr_ul_channel_estimation.c`, `nr_ulsch_demodulation.c` |
| VRB2 hardware FFT offload & pipelining | `fft_queue.inc`, `fft_probe.inc`, `queue_split.inc`, `batch.inc`, `lane_stream.inc`, `fast_io.inc`, `oai_patch_scripts/{device_probe_patch,hw_live,batch_patch,io_patch}.py` | DPDK BBDEV FFT queue setup, split submit/await, contiguous packing |
| DMRS-first early CE & demodulation | `early_ce.inc`, `early_dem.inc`, `cb_pre.inc`, `rx_team.inc`, `oai_patch_scripts/{early_patch,cb_patch,chip_patch,locality,residency,reuse_patch,last_patch}.py` | Early DMRS channel estimation & symbol pipeline overlap |
| Noise/level batching & tail scaling | `noise_reduce.inc`, `tail_scale.inc`, `slot_counters.inc`, `oai_patch_scripts/{noise_patch,level_batch,kernel_patch,tail_patch}.py` | `nr_measurements_gNB.c`, slot-level counters & tail LLR scaling |
| AAL LLR scaling + FP16 comp + trace | `oai_patch_scripts/make_candidate.py`, `build_candidate.py`, `window59_candidates.py` | End-to-end candidate generator (verifies source anchors before patching) |
| Platform uncore floor helper | `floor.sh` | Intel `intel_uncore_frequency` sysfs snapshot/set/restore for repeatable Xeon 6 latency runs |

## 3. Running the Standalone Self-Tests

```bash
# On any x86_64 AVX-512 host (runs test_llr_scale natively, compiles + disassembles test_fp16_comp):
make x86-test

# On a Xeon 4/5/6 (AVX-512-FP16) host, also execute test_fp16_comp natively:
./05_xeon6_vrb2_oai/test_fp16_comp
```
