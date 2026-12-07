# SPDX-License-Identifier: LicenseRef-CSSL-1.0

# Top-level build & self-test Makefile for Tongji K3 + Xeon 6/VRB2 OAI WIP bundle
#
# Usage on SpacemiT K3 (native RISC-V):
#   make k3-build
#   make k3-test          # run on an A100 core (VLEN=1024, e.g. echo $$ > /proc/set_ai_thread && taskset -c 8 make k3-test)
#
# Usage on x86_64 host with RISC-V GCC >= 14 + QEMU >= 9:
#   make CROSS_COMPILE=riscv64-linux-gnu- k3-build
#   make CROSS_COMPILE=riscv64-linux-gnu- disasm-audit
#   make CROSS_COMPILE=riscv64-linux-gnu- QEMU_RVV1024="qemu-riscv64 -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=1024,zba=true,zbb=true,zbc=true,zbs=true,zvbb=true,zvbc=true" k3-test
#   make x86-test
#   make py-check

CROSS_COMPILE ?=
RV_CC         := $(CROSS_COMPILE)gcc
RV_OBJDUMP    := $(CROSS_COMPILE)objdump
HOST_CC       ?= gcc
QEMU_RVV1024  ?=

RV_FLAGS_SCALAR     := -O2 -march=rv64gc -fno-tree-vectorize -fno-lto -Wall -Wextra
RV_FLAGS_ZICBOM     := -O2 -march=rv64gc_zicbom -fno-lto -Wall -Wextra
RV_FLAGS_ZBC        := -O2 -march=rv64gc_zba_zbb_zbc_zbs -fno-tree-vectorize -fno-lto -fPIC -shared
RV_FLAGS_VLA        := -O2 -march=rv64gcv_zba_zbb_zbc_zbs_zvbb_zvbc -fno-lto -fPIC -shared
RV_FLAGS_N1024      := -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto -fPIC -shared
RV_FLAGS_N1024_FP16 := -O2 -march=rv64gcv_zvl1024b_zfh_zvfh_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto

INC_ALL := -I. -I01_ldpc_a100_layered -I03_planar_bailey_fft \
           -I04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc \
           -I04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai

.PHONY: all k3-build build-01 build-01b build-02 build-03 build-04 k3-test x86-test py-check disasm-audit clean

all: k3-build

k3-build: build-01 build-01b build-02 build-03 build-04

build-01:
	$(RV_CC) $(RV_FLAGS_VLA)   01_ldpc_a100_layered/d5_ldpc_vla.c   -o 01_ldpc_a100_layered/libd5_ldpc_vla.so
	$(RV_CC) $(RV_FLAGS_N1024) 01_ldpc_a100_layered/d5_ldpc_n1024.c -o 01_ldpc_a100_layered/libd5_ldpc_n1024.so
	$(RV_CC) $(RV_FLAGS_SCALAR) 01_ldpc_a100_layered/test_ldpc_selftest.c 01_ldpc_a100_layered/d5_ldpc_scalar.c -ldl -lm -o 01_ldpc_a100_layered/test_ldpc_selftest
	$(RV_CC) $(RV_FLAGS_SCALAR) $(INC_ALL) 01_ldpc_a100_layered/d5_bench.c \
		01_ldpc_a100_layered/d5_ldpc_scalar.c 03_planar_bailey_fft/d2_fft_scalar.c \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/d3_scalar.c \
		04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_scalar.c \
		-ldl -lpthread -lm -o 01_ldpc_a100_layered/d5_bench
	$(RV_CC) $(RV_FLAGS_SCALAR) -fPIC -c 01_ldpc_a100_layered/oai_integration/t5q_graph.c -I01_ldpc_a100_layered/oai_integration -o 01_ldpc_a100_layered/oai_integration/t5q_graph.o
	$(RV_CC) $(RV_FLAGS_SCALAR) -fPIC -c 01_ldpc_a100_layered/oai_integration/t5q_work.c  -I01_ldpc_a100_layered/oai_integration -o 01_ldpc_a100_layered/oai_integration/t5q_work.o
	$(RV_CC) $(RV_FLAGS_SCALAR) -fPIC -c 01_ldpc_a100_layered/oai_integration/f63_ldpc_v1024_fast_plan.c -I01_ldpc_a100_layered/oai_integration -o 01_ldpc_a100_layered/oai_integration/f63_ldpc_v1024_fast_plan.o
	$(RV_CC) $(RV_FLAGS_N1024)  -c 01_ldpc_a100_layered/oai_integration/f63_ldpc_v1024_fast.c -I01_ldpc_a100_layered/oai_integration -o 01_ldpc_a100_layered/oai_integration/f63_ldpc_v1024_fast.o
	$(RV_CC) -shared 01_ldpc_a100_layered/oai_integration/f63_ldpc_v1024_fast.o \
		01_ldpc_a100_layered/oai_integration/f63_ldpc_v1024_fast_plan.o \
		-o 01_ldpc_a100_layered/oai_integration/libf63_ldpc_v1024_fast.so
	$(RV_CC) $(RV_FLAGS_SCALAR) -I. -I01_ldpc_a100_layered/oai_integration \
		01_ldpc_a100_layered/oai_integration/test_f63_fast_selftest.c \
		01_ldpc_a100_layered/oai_integration/t5q_graph.o \
		01_ldpc_a100_layered/oai_integration/t5q_work.o \
		01_ldpc_a100_layered/oai_integration/f63_ldpc_v1024_fast_plan.o \
		-ldl -lm -o 01_ldpc_a100_layered/oai_integration/test_f63_fast_selftest
	$(RV_CC) $(RV_FLAGS_SCALAR) -c 01_ldpc_a100_layered/oai_integration/oai_flooding_rvv_patch/spacemit_hmp.c \
		-I01_ldpc_a100_layered/oai_integration/oai_flooding_rvv_patch \
		-o 01_ldpc_a100_layered/oai_integration/oai_flooding_rvv_patch/spacemit_hmp.o

build-01b:
	$(MAKE) -C 01b_ldpc_bg2_and_bler20 CROSS_COMPILE=$(CROSS_COMPILE) BG1_PKG=.. bg2

build-02:
	$(RV_CC) $(RV_FLAGS_ZICBOM) 02_ai_dma_tcm/dma_tcm.c -o 02_ai_dma_tcm/dma_tcm

build-03:
	$(RV_CC) $(RV_FLAGS_N1024) 03_planar_bailey_fft/d2_fft_bailey_n1024.c -o 03_planar_bailey_fft/libd2_bailey_n1024.so
	$(RV_CC) $(RV_FLAGS_SCALAR) 03_planar_bailey_fft/test_fft_selftest.c 03_planar_bailey_fft/d2_fft_scalar.c -ldl -lm -o 03_planar_bailey_fft/test_fft_selftest
	$(RV_CC) $(RV_FLAGS_SCALAR) -I. -I03_planar_bailey_fft 03_planar_bailey_fft/d2_fft_bench.c 03_planar_bailey_fft/d2_fft_scalar.c -ldl -lm -o 03_planar_bailey_fft/d2_fft_bench
	$(RV_CC) $(RV_FLAGS_N1024)  -c 03_planar_bailey_fft/oai_dfts_bridge/f63_fft_bailey.c -I03_planar_bailey_fft/oai_dfts_bridge -o 03_planar_bailey_fft/oai_dfts_bridge/f63_fft_bailey.o
	$(RV_CC) $(RV_FLAGS_SCALAR) -fPIC -c 03_planar_bailey_fft/oai_dfts_bridge/f63_fft_bailey_plan.c -I03_planar_bailey_fft/oai_dfts_bridge -o 03_planar_bailey_fft/oai_dfts_bridge/f63_fft_bailey_plan.o
	$(RV_CC) $(RV_FLAGS_N1024)  -c 03_planar_bailey_fft/oai_dfts_bridge/f63_bailey_f43_provider.c -I03_planar_bailey_fft/oai_dfts_bridge -o 03_planar_bailey_fft/oai_dfts_bridge/f63_bailey_f43_provider.o
	$(RV_CC) -shared 03_planar_bailey_fft/oai_dfts_bridge/f63_bailey_f43_provider.o \
		03_planar_bailey_fft/oai_dfts_bridge/f63_fft_bailey.o \
		03_planar_bailey_fft/oai_dfts_bridge/f63_fft_bailey_plan.o \
		-lpthread -lm -o 03_planar_bailey_fft/oai_dfts_bridge/libf63_bailey_f43.so
	$(RV_CC) $(RV_FLAGS_SCALAR) -fPIC -c 03_planar_bailey_fft/oai_dfts_bridge/f63_dfts_scalar.c -o 03_planar_bailey_fft/oai_dfts_bridge/f63_dfts_scalar.o
	$(RV_CC) $(RV_FLAGS_SCALAR) -I03_planar_bailey_fft/oai_dfts_bridge \
		03_planar_bailey_fft/oai_dfts_bridge/test_f63_fft_bridge_selftest.c \
		03_planar_bailey_fft/oai_dfts_bridge/f63_dfts_scalar.o \
		-ldl -lm -o 03_planar_bailey_fft/oai_dfts_bridge/test_f63_fft_bridge_selftest

build-04: build-01
	$(RV_CC) $(RV_FLAGS_ZBC)   04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_zbc.c 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_scalar.c -o 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/libd4_zbc.so
	$(RV_CC) $(RV_FLAGS_VLA)   04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_vla.c -o 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/libd4_vla.so
	$(RV_CC) $(RV_FLAGS_N1024) 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_n1024_zvbc.c -o 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/libd4_n1024_zvbc.so
	$(RV_CC) $(RV_FLAGS_SCALAR) 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/test_crc_selftest.c 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_scalar.c -ldl -lm -o 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/test_crc_selftest
	$(RV_CC) $(RV_FLAGS_SCALAR) -I. -I04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_bench.c 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_scalar.c -ldl -lm -o 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_bench
	$(RV_CC) $(RV_FLAGS_N1024) 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/d3_n1024.c -lm -o 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/libd3_n1024.so
	$(RV_CC) $(RV_FLAGS_N1024_FP16) -c 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/edge_ai_legacy.c -o 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/edge_ai_legacy.o
	$(RV_CC) -O2 -march=rv64gc_zfh -fno-tree-vectorize -fno-lto $(INC_ALL) \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/paced_guard.c \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/edge_ai_legacy.o \
		01_ldpc_a100_layered/d5_ldpc_scalar.c \
		03_planar_bailey_fft/d2_fft_scalar.c \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/d3_scalar.c \
		04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_scalar.c \
		-ldl -lpthread -lm -o 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/paced_guard
	$(RV_CC) -O2 -march=rv64gcv -fno-lto -Wall -Wextra -I. -I01_ldpc_a100_layered -c 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/mem_topology.c -o 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/mem_topology.o
	$(RV_CC) $(RV_FLAGS_SCALAR) -c 01_ldpc_a100_layered/d5_ldpc_scalar.c -o 01_ldpc_a100_layered/d5_ldpc_scalar.o
	$(RV_CC) -O2 -fno-lto 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/mem_topology.o \
		01_ldpc_a100_layered/d5_ldpc_scalar.o \
		01_ldpc_a100_layered/libd5_ldpc_n1024.so \
		-Wl,-rpath,'$$ORIGIN/../../01_ldpc_a100_layered' -lpthread -o 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/mem_topology
	$(RV_CC) -O2 -march=rv64gcv -fno-lto -Wall -Wextra 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/tcm_verify_x100.c -o 04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/tcm_verify_x100

k3-test: build-01 build-01b build-03 build-04
	cd 01_ldpc_a100_layered && $(QEMU_RVV1024) ./test_ldpc_selftest
	cd 01b_ldpc_bg2_and_bler20 && $(QEMU_RVV1024) ./test_bg2_selftest
	cd 01_ldpc_a100_layered/oai_integration && $(QEMU_RVV1024) ./test_f63_fast_selftest
	cd 03_planar_bailey_fft && $(QEMU_RVV1024) ./test_fft_selftest
	cd 03_planar_bailey_fft/oai_dfts_bridge && $(QEMU_RVV1024) ./test_f63_fft_bridge_selftest
	cd 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc && $(QEMU_RVV1024) ./test_crc_selftest

disasm-audit: build-01 build-01b build-02 build-03 build-04
	@echo "=== Disasm Audit: LDPC N1024 (expect 0 vlseg/vsseg; vs[1248]r.v reported for info) ==="
	@echo -n "d5_ldpc_n1024 vlseg/vsseg insns:  "; $(RV_OBJDUMP) -d 01_ldpc_a100_layered/libd5_ldpc_n1024.so | grep -Ec '\bv[ls]seg[0-9]+e[0-9]+\.v\b' || true
	@echo -n "d5_ldpc_n1024 vs[1248]r.v (info): "; $(RV_OBJDUMP) -d 01_ldpc_a100_layered/libd5_ldpc_n1024.so | grep -Ec '\bvs[1248]r\.v\b' || true
	@echo -n "f63_ldpc_v1024_fast vlseg/vsseg:  "; $(RV_OBJDUMP) -d 01_ldpc_a100_layered/oai_integration/libf63_ldpc_v1024_fast.so | grep -Ec '\bv[ls]seg[0-9]+e[0-9]+\.v\b' || true
	@echo -n "f63_ldpc_v1024_fast vbrev8.v:     "; $(RV_OBJDUMP) -d 01_ldpc_a100_layered/oai_integration/libf63_ldpc_v1024_fast.so | grep -Ec '\bvbrev8\.v\b' || true
	@echo "=== Disasm Audit: BG2 N1024 (expect 0 vlseg/vsseg, 0 vs[1248]r.v spills) ==="
	@$(MAKE) -s -C 01b_ldpc_bg2_and_bler20 CROSS_COMPILE=$(CROSS_COMPILE) disasm-bg2
	@echo "=== Disasm Audit: /dev/ai_dma Zicbom (expect >0 cbo.flush) ==="
	@echo -n "dma_tcm cbo.flush insns:          "; $(RV_OBJDUMP) -d 02_ai_dma_tcm/dma_tcm | grep -Ec '\bcbo\.flush\b' || true
	@echo "=== Disasm Audit: Bailey FFT N1024 (expect 0 vlseg, 0 vrgather) ==="
	@echo -n "d2_bailey vlseg insns:            "; $(RV_OBJDUMP) -d 03_planar_bailey_fft/libd2_bailey_n1024.so | grep -Ec '\bvlseg[0-9]+e[0-9]+\.v\b' || true
	@echo -n "d2_bailey vrgather insns:         "; $(RV_OBJDUMP) -d 03_planar_bailey_fft/libd2_bailey_n1024.so | grep -Ec '\bvrgather\b' || true
	@echo -n "f63_bailey vlseg insns:           "; $(RV_OBJDUMP) -d 03_planar_bailey_fft/oai_dfts_bridge/libf63_bailey_f43.so | grep -Ec '\bvlseg[0-9]+e[0-9]+\.v\b' || true
	@echo -n "f63_bailey vrgather insns:        "; $(RV_OBJDUMP) -d 03_planar_bailey_fft/oai_dfts_bridge/libf63_bailey_f43.so | grep -Ec '\bvrgather\b' || true
	@echo "=== Disasm Audit: Zvbc CRC-24A (expect >0 vclmul, vclmulh, vbrev8) ==="
	@echo -n "d4_n1024_zvbc vclmul insns:       "; $(RV_OBJDUMP) -d 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/libd4_n1024_zvbc.so | grep -Ec '\bvclmul\.v[vx]\b' || true
	@echo -n "d4_n1024_zvbc vclmulh insns:      "; $(RV_OBJDUMP) -d 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/libd4_n1024_zvbc.so | grep -Ec '\bvclmulh\.v[vx]\b' || true
	@echo -n "d4_n1024_zvbc vbrev8 insns:       "; $(RV_OBJDUMP) -d 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/libd4_n1024_zvbc.so | grep -Ec '\bvbrev8\.v\b' || true

x86-test:
	$(HOST_CC) -O2 -Wall -Wextra -mavx512f -mavx512bw -mavx512vl -mavx512dq -I05_xeon6_vrb2_oai 05_xeon6_vrb2_oai/test_llr_scale.c -o 05_xeon6_vrb2_oai/test_llr_scale
	./05_xeon6_vrb2_oai/test_llr_scale
	$(HOST_CC) -O2 -Wall -Wextra -mavx512fp16 -mavx512bw -mavx512vl -I05_xeon6_vrb2_oai 05_xeon6_vrb2_oai/test_fp16_comp.c -lm -o 05_xeon6_vrb2_oai/test_fp16_comp
	@echo -n "AVX-512 FP16 vfcmulcph insns: "; objdump -d 05_xeon6_vrb2_oai/test_fp16_comp | grep -Ec '\bvfcmulcph\b' || true

py-check:
	python3 -m py_compile 01_ldpc_a100_layered/oai_integration/*.py \
		01b_ldpc_bg2_and_bler20/*.py \
		01_ldpc_a100_layered/oai_integration/oai_flooding_rvv_patch/*.py \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/*.py \
		05_xeon6_vrb2_oai/oai_patch_scripts/*.py
	@echo "PY_COMPILE_ALL PASS"

clean:
	$(MAKE) -C 01b_ldpc_bg2_and_bler20 clean
	rm -f 01_ldpc_a100_layered/*.so 01_ldpc_a100_layered/*.o 01_ldpc_a100_layered/test_ldpc_selftest 01_ldpc_a100_layered/d5_bench \
		01_ldpc_a100_layered/oai_integration/*.o 01_ldpc_a100_layered/oai_integration/*.so \
		01_ldpc_a100_layered/oai_integration/test_f63_fast_selftest \
		01_ldpc_a100_layered/oai_integration/oai_flooding_rvv_patch/*.o \
		02_ai_dma_tcm/dma_tcm \
		03_planar_bailey_fft/*.so 03_planar_bailey_fft/test_fft_selftest 03_planar_bailey_fft/d2_fft_bench \
		03_planar_bailey_fft/oai_dfts_bridge/*.o 03_planar_bailey_fft/oai_dfts_bridge/*.so \
		03_planar_bailey_fft/oai_dfts_bridge/test_f63_fft_bridge_selftest \
		04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/*.so 04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/test_crc_selftest \
		04_zvbc_crc24a_and_tcm_cotenancy/crc24a_zvbc/d4_bench \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/*.so \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/*.o \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/paced_guard \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/mem_topology \
		04_zvbc_crc24a_and_tcm_cotenancy/tcm_partition_guarded_ai/tcm_verify_x100 \
		05_xeon6_vrb2_oai/test_llr_scale 05_xeon6_vrb2_oai/test_fp16_comp
	find . -name '__pycache__' -type d -exec rm -rf {} +
