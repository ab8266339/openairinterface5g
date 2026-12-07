# SPDX-License-Identifier: LicenseRef-CSSL-1.0

# F65: A100 Layered Mirrored-TCM BG2 + 20-Iter Multi-Segment BLER Validation
# Real file targets (never forces unnecessary rebuilds on native RISC-V)

CROSS_COMPILE  ?=
CC             ?= $(CROSS_COMPILE)gcc
OBJDUMP        ?= $(CROSS_COMPILE)objdump
BG1_PKG        ?= ..
BG1_DIR        := $(BG1_PKG)/01_ldpc_a100_layered

CFLAGS_SCALAR  := -O2 -march=rv64gc -fno-tree-vectorize -fno-lto -Wall -Wextra
CFLAGS_VLA     := -O2 -march=rv64gcv_zba_zbb_zbc_zbs_zvbb_zvbc -fno-lto -fPIC -shared -Wall -Wextra
CFLAGS_N1024   := -O2 -march=rv64gcv_zvl1024b_zba_zbb_zbc_zbs_zvbb_zvbc -mrvv-vector-bits=zvl -fno-lto -fPIC -shared -Wall -Wextra

.PHONY: all bg2 disasm-bg2 clean

all: bg2

bg2: libd5_bg2_vla.so libd5_bg2_n1024.so test_bg2_selftest bench_bg2

libd5_bg2_vla.so: d5_bg2_vla.c d5_bg2_abi.h
	$(CC) $(CFLAGS_VLA) d5_bg2_vla.c -o $@

libd5_bg2_n1024.so: d5_bg2_n1024.c d5_bg2_abi.h
	$(CC) $(CFLAGS_N1024) d5_bg2_n1024.c -o $@

d5_bg2_scalar.o: d5_bg2_scalar.c d5_bg2_abi.h f64_3gpp_bg2_tables.h
	$(CC) $(CFLAGS_SCALAR) -c d5_bg2_scalar.c -o $@

test_bg2_selftest: test_bg2_selftest.c d5_bg2_scalar.o d5_bg2_abi.h f64_3gpp_bg2_tables.h
	$(CC) $(CFLAGS_SCALAR) test_bg2_selftest.c d5_bg2_scalar.o -ldl -lm -o $@

bench_bg2: bench_bg2.c d5_bg2_scalar.o d5_bg2_abi.h f64_3gpp_bg2_tables.h
	$(CC) $(CFLAGS_SCALAR) -I$(BG1_PKG) -I$(BG1_DIR) bench_bg2.c d5_bg2_scalar.o -ldl -lm -o $@

disasm-bg2: libd5_bg2_n1024.so
	@echo "=== Disasm Audit: BG2 N1024 (expect 0 vlseg/vsseg, 0 vs[1248]r.v vector spills!) ==="
	@echo -n "d5_bg2_n1024 vlseg/vsseg insns: "; $(OBJDUMP) -d libd5_bg2_n1024.so | grep -Ec '\bv[ls]seg[0-9]+e[0-9]+\.v\b' || true
	@echo -n "d5_bg2_n1024 vs[1248]r.v spills: "; $(OBJDUMP) -d libd5_bg2_n1024.so | grep -Ec '\bvs[1248]r\.v\b' || true
	@echo -n "d5_bg2_n1024 vl[1248]r.v fills:  "; $(OBJDUMP) -d libd5_bg2_n1024.so | grep -Ec '\bvl[1248]r\.v\b' || true
	@echo -n "d5_bg2_n1024 vbrev8.v insns:     "; $(OBJDUMP) -d libd5_bg2_n1024.so | grep -Ec '\bvbrev8\.v\b' || true

clean:
	rm -f *.o *.so test_bg2_selftest bench_bg2 bler20_multiseg
