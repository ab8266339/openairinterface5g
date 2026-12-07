#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
"""Wire RVV cnProcPc + llr2bit into OAI headers; enable spacemit profiling."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARKER_PC = "NR_LDPC_SPACEMIT_RVV cnProcPc"
MARKER_BIT = "NR_LDPC_SPACEMIT_RVV llr2bit"
MARKER_BIT_PACKED = "NR_LDPC_SPACEMIT_RVV llr2bitPacked"
MARKER_PROF = "SPACEMIT_LDPC_PROFILE unify"


def die(msg: str) -> None:
    raise SystemExit(msg)


def patch_cnproc_pc(cn: Path, hdr: Path) -> None:
    dest = cn.parent / "nrLDPC_cnProcPc_rvv.h"
    shutil.copy2(hdr, dest)
    print(f"installed {dest}")
    text = cn.read_text(encoding="utf-8", errors="replace")
    if MARKER_PC in text:
        print(f"skip cnProcPc dispatch: {cn}")
        return
    if '#include "nrLDPC_cnProc_rvv.h"' in text:
        text = text.replace(
            '#include "nrLDPC_cnProc_rvv.h"\n',
            '#include "nrLDPC_cnProc_rvv.h"\n'
            '#include "nrLDPC_cnProcPc_rvv.h"\n',
            1,
        )
    else:
        die("cnProc.h: expected prior spacemit cnProc include")

    old = """static inline uint32_t nrLDPC_cnProcPc_BG1(t_nrLDPC_lut* p_lut, int8_t* cnProcBuf, int8_t* cnProcBufRes, uint16_t Z)
{
    const uint8_t*  lut_numCnInCnGroups   = p_lut->numCnInCnGroups;
"""
    new = """static inline uint32_t nrLDPC_cnProcPc_BG1(t_nrLDPC_lut* p_lut, int8_t* cnProcBuf, int8_t* cnProcBufRes, uint16_t Z)
{
#if defined(NR_LDPC_SPACEMIT_RVV) /* """ + MARKER_PC + """ */
    return nrLDPC_cnProcPc_BG1_rvv(p_lut, cnProcBuf, cnProcBufRes, Z);
#endif
    const uint8_t*  lut_numCnInCnGroups   = p_lut->numCnInCnGroups;
"""
    if old not in text:
        die("cnProcPc_BG1 not found")
    text = text.replace(old, new, 1)

    old2 = """static inline uint32_t nrLDPC_cnProcPc_BG2(t_nrLDPC_lut* p_lut, int8_t* cnProcBuf, int8_t* cnProcBufRes, uint16_t Z)
{
"""
    # BG2 may have different first lines — find exact
    idx = text.find("static inline uint32_t nrLDPC_cnProcPc_BG2")
    if idx < 0:
        die("cnProcPc_BG2 not found")
    brace = text.find("{", idx)
    insert_at = brace + 1
    inject = (
        "\n#if defined(NR_LDPC_SPACEMIT_RVV) /* "
        + MARKER_PC
        + " */\n"
        "    return nrLDPC_cnProcPc_BG2_rvv(p_lut, cnProcBuf, cnProcBufRes, Z);\n"
        "#endif\n"
    )
    text = text[:insert_at] + inject + text[insert_at:]
    cn.write_text(text, encoding="utf-8")
    print(f"patched cnProcPc in {cn}")


def patch_llr2bit(bn: Path, hdr: Path) -> None:
    dest = bn.parent / "nrLDPC_llr2bit_rvv.h"
    shutil.copy2(hdr, dest)
    print(f"installed {dest}")
    text = bn.read_text(encoding="utf-8", errors="replace")
    if '#include "nrLDPC_llr2bit_rvv.h"' not in text:
        if '#include "nrLDPC_bnProc_rvv.h"\n#endif\n' in text:
            text = text.replace(
                '#include "nrLDPC_bnProc_rvv.h"\n#endif\n',
                '#include "nrLDPC_bnProc_rvv.h"\n'
                '#include "nrLDPC_llr2bit_rvv.h"\n#endif\n',
                1,
            )
        elif '#include "nrLDPC_bnProc_rvv.h"\n' in text:
            text = text.replace(
                '#include "nrLDPC_bnProc_rvv.h"\n',
                '#include "nrLDPC_bnProc_rvv.h"\n'
                '#include "nrLDPC_llr2bit_rvv.h"\n',
                1,
            )
        else:
            die("bnProc.h: missing spacemit include gate")

    if MARKER_BIT not in text:
        old = """static inline void nrLDPC_llr2bit(uint8_t* out, int8_t* llrOut, uint16_t numLLR)
{
    simde__m256i* p_llrOut = (simde__m256i*) llrOut;
"""
        new = """static inline void nrLDPC_llr2bit(uint8_t* out, int8_t* llrOut, uint16_t numLLR)
{
#if defined(NR_LDPC_SPACEMIT_RVV) /* """ + MARKER_BIT + """ */
    nrLDPC_llr2bit_rvv(out, llrOut, numLLR);
    return;
#endif
    simde__m256i* p_llrOut = (simde__m256i*) llrOut;
"""
        if old not in text:
            die("llr2bit not found")
        text = text.replace(old, new, 1)
        print(f"patched llr2bit in {bn}")
    else:
        print(f"skip llr2bit dispatch: {bn}")

    if MARKER_BIT_PACKED not in text:
        old_p = """static inline void nrLDPC_llr2bitPacked(uint8_t* out, int8_t* llrOut, uint16_t numLLR)
{
    const uint8_t constShuffle[32] __attribute__((aligned(32))) =
"""
        new_p = """static inline void nrLDPC_llr2bitPacked(uint8_t* out, int8_t* llrOut, uint16_t numLLR)
{
#if defined(NR_LDPC_SPACEMIT_RVV) /* """ + MARKER_BIT_PACKED + """ */
    nrLDPC_llr2bitPacked_rvv(out, llrOut, numLLR);
    return;
#endif
    const uint8_t constShuffle[32] __attribute__((aligned(32))) =
"""
        if old_p not in text:
            die("llr2bitPacked not found")
        text = text.replace(old_p, new_p, 1)
        print(f"patched llr2bitPacked in {bn}")
    else:
        print(f"skip llr2bitPacked dispatch: {bn}")

    bn.write_text(text, encoding="utf-8")


def patch_profiler(dec: Path) -> None:
    text = dec.read_text(encoding="utf-8", errors="replace")
    if MARKER_PROF in text:
        print(f"skip profiler: {dec}")
        return
    # Enable pass-through profiler when building spacemit with SPACEMIT_LDPC_PROFILE
    old = """//#define NR_LDPC_PROFILER_DETAIL(a) a
#define NR_LDPC_PROFILER_DETAIL(a)
"""
    new = """//#define NR_LDPC_PROFILER_DETAIL(a) a
#if defined(SPACEMIT_LDPC_PROFILE) /* """ + MARKER_PROF + """ */
#define NR_LDPC_PROFILER_DETAIL(a) a
#else
#define NR_LDPC_PROFILER_DETAIL(a)
#endif
"""
    if old not in text:
        die("profiler macros not found")
    text = text.replace(old, new, 1)

    # Unify #ifdef blocks to function-like macro so enabling DETAIL covers everything
    text = text.replace(
        """#ifdef NR_LDPC_PROFILER_DETAIL
    start_meas(&p_profiler->bn2cnProcBuf);
#endif""",
        "NR_LDPC_PROFILER_DETAIL(start_meas(&p_profiler->bn2cnProcBuf));",
    )
    text = text.replace(
        """#ifdef NR_LDPC_PROFILER_DETAIL
    stop_meas(&p_profiler->bn2cnProcBuf);
#endif""",
        "NR_LDPC_PROFILER_DETAIL(stop_meas(&p_profiler->bn2cnProcBuf));",
    )
    text = text.replace(
        """#ifdef NR_LDPC_PROFILER_DETAIL
        start_meas(&p_profiler->cnProc);
#endif""",
        "NR_LDPC_PROFILER_DETAIL(start_meas(&p_profiler->cnProc));",
    )
    text = text.replace(
        """#ifdef NR_LDPC_PROFILER_DETAIL
        stop_meas(&p_profiler->cnProc);
#endif""",
        "NR_LDPC_PROFILER_DETAIL(stop_meas(&p_profiler->cnProc));",
    )
    text = text.replace(
        """#ifdef NR_LDPC_PROFILER_DETAIL
        start_meas(&p_profiler->cn2bnProcBuf);
#endif""",
        "NR_LDPC_PROFILER_DETAIL(start_meas(&p_profiler->cn2bnProcBuf));",
    )
    text = text.replace(
        """#ifdef NR_LDPC_PROFILER_DETAIL
        stop_meas(&p_profiler->cn2bnProcBuf);
#endif""",
        "NR_LDPC_PROFILER_DETAIL(stop_meas(&p_profiler->cn2bnProcBuf));",
    )
    dec.write_text(text, encoding="utf-8")
    print(f"patched profiler in {dec}")


def patch_cmake(cm: Path) -> None:
    text = cm.read_text(encoding="utf-8", errors="replace")
    if "SPACEMIT_LDPC_PROFILE" in text:
        print(f"skip cmake profile flag: {cm}")
        return
    needle = "  target_compile_definitions(ldpc_spacemit PRIVATE NR_LDPC_SPACEMIT_RVV=1)\n"
    if needle not in text:
        die("cmake spacemit defs not found")
    text = text.replace(
        needle,
        needle
        + "  # Full stage timers for ldpctest (Astra P0); overhead separate from kernel time\n"
        + "  target_compile_definitions(ldpc_spacemit PRIVATE SPACEMIT_LDPC_PROFILE=1)\n",
        1,
    )
    cm.write_text(text, encoding="utf-8")
    print(f"patched cmake profile: {cm}")


def main() -> None:
    if len(sys.argv) < 3:
        die(f"usage: {sys.argv[0]} <oai-root> <patch-root>")
    oai = Path(sys.argv[1]).resolve()
    patch = Path(sys.argv[2]).resolve()
    base = patch / "openair1/PHY/CODING/nrLDPC_decoder_spacemit"
    patch_cnproc_pc(
        oai / "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_cnProc.h",
        base / "nrLDPC_cnProcPc_rvv.h",
    )
    patch_llr2bit(
        oai / "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_bnProc.h",
        base / "nrLDPC_llr2bit_rvv.h",
    )
    patch_profiler(oai / "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_decoder.c")
    patch_cmake(oai / "openair1/PHY/CODING/CMakeLists.txt")
    print("OK")


if __name__ == "__main__":
    main()
