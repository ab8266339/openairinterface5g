<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# 02 — SpacemiT K3 `/dev/ai_dma` ↔ `/dev/tcm` Userspace DMA Driver Code

## 1. Kernel & Device-Tree Requirements

**No custom kernel patches or device-tree changes are required** on stock Bianbu 4.0.4 (Linux `6.18.3-generic` on SpacemiT K3).

The stock live device tree already enables both the AI-DMA character interface and the 8 hardware channels:

- `/proc/device-tree/soc/aidma-dev@0`: `compatible = "ai-dma-dev"`, `status = "okay"`
- `/proc/device-tree/soc/hdma0@d8804000` … `hdma7@d880b000`: `compatible = "spacemit-ai-dmac"`, `status = "okay"`

This exposes the four device nodes used by `dma_tcm.c`:

| Device Node | Purpose |
|---|---|
| `/dev/tcm` | Maps the 3 MiB on-chip TCM (8 × 384 KiB slices) |
| `/dev/ai_dma` | Maps the DMA-capable DRAM buffer |
| `/dev/aidma_list` | Maps the 4 KiB request ring (`struct request`, 128 B aligned, `status` at offset 80) |
| `/dev/dma_msi` | Maps the MSI doorbell register and returns `hwirq` via `ioctl(msi_fd, 0, &hwirq)` |

## 2. ABI & Cache Coherency Notes

- Struct layout (`struct pack_params`, `struct transfer`, `struct request`) comes directly from SpacemiT K3 BSP `k3-br-v1.0.5` (`drivers/dma/ai_dma.h` and `ai_dma_dev.c`) and is guarded by `_Static_assert(offsetof(struct request, status) == 80 && sizeof(struct request) == 128)`.
- Because the DRAM side is non-coherent with respect to `hdma`, `dma_tcm.c` issues Zicbom `cbo.flush` + `fence iorw,iorw` around the DRAM buffer before submission and after completion (`status == DONE`).
- Compile with `-march=rv64gc_zicbom` (so `cbo.flush` assembles cleanly).

## 3. Build & Run on SpacemiT K3

```bash
gcc -O2 -march=rv64gc_zicbom -fno-lto -Wall -Wextra dma_tcm.c -o dma_tcm
# Run on an A100 core (e.g., CPU 8):
# Usage: ./dma_tcm <bytes: 4096|65536|262144> <cacheline: 32|64|128>
echo $$ > /proc/set_ai_thread
taskset -c 8 ./dma_tcm 262144 64
```

## 4. Reference Hardware Verification (Stock Bianbu 4.0.4, K3)

Previously verified on live K3 hardware across 198 bidirectional transfers (`dram_to_tcm` and `tcm_to_dram`, sizes 4 KiB / 64 KiB / 256 KiB, cacheline 64 B):

- **Data integrity**: 0 byte mismatches across all 198 transfers.
- **Interrupt verification**: `/proc/interrupts` incremented by +198 on both `d8804000.hdma0` and `soc:aidma-dev@0`.
- **Observed throughput**: ~5.9–6.3 GB/s at 256 KiB (~41–43 µs round-trip); small 4 KiB transfers are doorbell/completion-latency dominated (~5.4 µs).
