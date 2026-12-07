#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
"""Apply SpacemiT K3 LDPC RVV + HMP patch onto an OAI source tree."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARKER_CN = "NR_LDPC_SPACEMIT_RVV cnProc"
MARKER_DEC = "NR_LDPC_SPACEMIT_RVV LDPCinit"
MARKER_CMAKE = "ldpc_spacemit"


def die(msg: str) -> None:
    raise SystemExit(msg)


def patch_cnproc(cn: Path, rvv_hdr: Path) -> None:
    # Always refresh the RVV header even if dispatch was already patched.
    dest = cn.parent / "nrLDPC_cnProc_rvv.h"
    shutil.copy2(rvv_hdr, dest)
    print(f"installed {dest}")

    text = cn.read_text(encoding="utf-8", errors="replace")
    if MARKER_CN in text:
        print(f"skip cnProc dispatch (already patched): {cn}")
        return


    needle_include = '#include "PHY/sse_intrin.h"\n'
    if needle_include not in text:
        die("cnProc.h: missing sse_intrin include")
    insert_inc = (
        needle_include
        + "\n#if defined(NR_LDPC_SPACEMIT_RVV)\n"
        + '#include "nrLDPC_cnProc_rvv.h"\n'
        + "#endif\n"
    )
    text = text.replace(needle_include, insert_inc, 1)

    old_bg1 = """    for (int grp = 0; grp < 9; grp++) {
        if (lut_numCnInCnGroups[grp] == 0)
            continue;
#if defined(__AVX512BW__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 63) >> 6;
        uint32_t off = (lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX) >> 6;
        nrLDPC_cnProc_group_2pass_512(
            (simde__m512i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m512i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#elif defined(__AVX2__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 31) >> 5;
        uint32_t off = (lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX) >> 5;
        nrLDPC_cnProc_group_2pass(
            (simde__m256i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m256i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#else
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 15) >> 4;
        uint32_t off = (lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX) >> 4;
        nrLDPC_cnProc_group_2pass_128(
            (simde__m128i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m128i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#endif
    }
}

/**
 * \\brief Two-pass min-sum CN processing for BG2.
"""

    new_bg1 = """    for (int grp = 0; grp < 9; grp++) {
        if (lut_numCnInCnGroups[grp] == 0)
            continue;
#if defined(NR_LDPC_SPACEMIT_RVV) /* """ + MARKER_CN + """ */
        {
            uint32_t nEl = (uint32_t)lut_numCnInCnGroups[grp] * Z;
            uint32_t byteOff = lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX;
            nrLDPC_cnProc_group_2pass_rvv(
                &cnProcBuf[lut_startAddrCnGroups[grp]],
                &cnProcBufRes[lut_startAddrCnGroups[grp]],
                numBN_per_group[grp], nEl, byteOff);
        }
#elif defined(__AVX512BW__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 63) >> 6;
        uint32_t off = (lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX) >> 6;
        nrLDPC_cnProc_group_2pass_512(
            (simde__m512i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m512i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#elif defined(__AVX2__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 31) >> 5;
        uint32_t off = (lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX) >> 5;
        nrLDPC_cnProc_group_2pass(
            (simde__m256i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m256i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#else
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 15) >> 4;
        uint32_t off = (lut_numCnInCnGroups_BG1_R13[grp] * NR_LDPC_ZMAX) >> 4;
        nrLDPC_cnProc_group_2pass_128(
            (simde__m128i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m128i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#endif
    }
}

/**
 * \\brief Two-pass min-sum CN processing for BG2.
"""
    if old_bg1 not in text:
        die("cnProc.h: BG1_2pass dispatch block not found")
    text = text.replace(old_bg1, new_bg1, 1)

    old_bg2 = """    for (int grp = 0; grp < 6; grp++) {
        if (lut_numCnInCnGroups[grp] == 0)
            continue;
#if defined(__AVX512BW__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 63) >> 6;
        uint32_t off = (lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX) >> 6;
        nrLDPC_cnProc_group_2pass_512(
            (simde__m512i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m512i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#elif defined(__AVX2__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 31) >> 5;
        uint32_t off = (lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX) >> 5;
        nrLDPC_cnProc_group_2pass(
            (simde__m256i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m256i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#else
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 15) >> 4;
        uint32_t off = (lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX) >> 4;
        nrLDPC_cnProc_group_2pass_128(
            (simde__m128i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m128i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#endif
    }
}
"""

    new_bg2 = """    for (int grp = 0; grp < 6; grp++) {
        if (lut_numCnInCnGroups[grp] == 0)
            continue;
#if defined(NR_LDPC_SPACEMIT_RVV) /* """ + MARKER_CN + """ */
        {
            uint32_t nEl = (uint32_t)lut_numCnInCnGroups[grp] * Z;
            uint32_t byteOff = lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX;
            nrLDPC_cnProc_group_2pass_rvv(
                &cnProcBuf[lut_startAddrCnGroups[grp]],
                &cnProcBufRes[lut_startAddrCnGroups[grp]],
                numBN_per_group[grp], nEl, byteOff);
        }
#elif defined(__AVX512BW__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 63) >> 6;
        uint32_t off = (lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX) >> 6;
        nrLDPC_cnProc_group_2pass_512(
            (simde__m512i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m512i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#elif defined(__AVX2__)
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 31) >> 5;
        uint32_t off = (lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX) >> 5;
        nrLDPC_cnProc_group_2pass(
            (simde__m256i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m256i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#else
        uint32_t M   = ((uint32_t)lut_numCnInCnGroups[grp] * Z + 15) >> 4;
        uint32_t off = (lut_numCnInCnGroups_BG2_R15[grp] * NR_LDPC_ZMAX) >> 4;
        nrLDPC_cnProc_group_2pass_128(
            (simde__m128i *)&cnProcBuf   [lut_startAddrCnGroups[grp]],
            (simde__m128i *)&cnProcBufRes[lut_startAddrCnGroups[grp]],
            numBN_per_group[grp], M, off);
#endif
    }
}
"""
    if old_bg2 not in text:
        die("cnProc.h: BG2_2pass dispatch block not found")
    text = text.replace(old_bg2, new_bg2, 1)
    cn.write_text(text, encoding="utf-8")
    print(f"patched {cn}")


def patch_decoder(dec: Path) -> None:
    text = dec.read_text(encoding="utf-8", errors="replace")
    if MARKER_DEC in text:
        print(f"skip decoder (already patched): {dec}")
        return

    if '#include "log.h"\n' not in text:
        die("decoder: missing log.h include")
    text = text.replace(
        '#include "log.h"\n',
        '#include "log.h"\n'
        "#if defined(NR_LDPC_SPACEMIT_RVV) /* " + MARKER_DEC + " */\n"
        "#include <errno.h>\n"
        "#include <string.h>\n"
        '#include "common/utils/spacemit_hmp.h"\n'
        "#endif\n",
        1,
    )

    old = "int32_t LDPCinit()\n{\n  return 0;\n}\n"
    new = (
        "int32_t LDPCinit()\n"
        "{\n"
        "#if defined(NR_LDPC_SPACEMIT_RVV) /* " + MARKER_DEC + " */\n"
        "  if (spacemit_hmp_bind_ai_thread() != 0) {\n"
        "    if (errno == EAGAIN) {\n"
        '      LOG_I(PHY, "SpacemiT HMP skipped (SPACEMIT_NO_HMP), VLEN=%lu bits\\n",\n'
        "            (unsigned long)spacemit_rvv_vlen_bits());\n"
        "    } else {\n"
        '      LOG_W(PHY, "SpacemiT HMP bind failed errno=%d (%s); VLEN may stay on X100\\n",\n'
        "            errno, strerror(errno));\n"
        "    }\n"
        "  } else {\n"
        '    LOG_I(PHY, "SpacemiT HMP bound to A100 cluster, VLEN=%lu bits\\n",\n'
        "          (unsigned long)spacemit_rvv_vlen_bits());\n"
        "  }\n"
        "#endif\n"
        "  return 0;\n"
        "}\n"
    )
    if old not in text:
        die("decoder: LDPCinit stub not found")
    text = text.replace(old, new, 1)
    dec.write_text(text, encoding="utf-8")
    print(f"patched {dec}")


def patch_cmake(cm: Path, hmp_c: Path, hmp_h: Path, oai_root: Path) -> None:
    text = cm.read_text(encoding="utf-8", errors="replace")
    utils = oai_root / "common" / "utils"
    utils.mkdir(parents=True, exist_ok=True)
    shutil.copy2(hmp_c, utils / "spacemit_hmp.c")
    shutil.copy2(hmp_h, utils / "spacemit_hmp.h")
    print(f"installed HMP helpers under {utils}")

    if MARKER_CMAKE in text:
        print(f"skip CMakeLists (already patched): {cm}")
        return

    block = """
# SpacemiT K3: RVV cnProc (VLEN-adaptive) + HMP bind to A100 — """ + MARKER_CMAKE + """
if (CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  add_library(ldpc_spacemit MODULE
              nrLDPC_decoder/nrLDPC_decoder.c
              nrLDPC_encoder/ldpc_encoder_optim8segmulti.c
              ${CMAKE_SOURCE_DIR}/common/utils/spacemit_hmp.c
  )
  set_target_properties(ldpc_spacemit PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(ldpc_spacemit PRIVATE ldpc_segment)
  # zvl256b: binary runs on X100; on A100 vsetvl still yields VLMAX=128 (VLEN=1024).
  # zvbb: vbrev8 for packed hard-decision (both clusters advertise zvbb).
  # Prefer loading this .so after /proc/set_ai_thread + A100 affinity (LDPCinit does HMP).
  target_compile_options(ldpc_spacemit PRIVATE
    -march=rv64gcv_zvl256b_zvbb
    -DNR_LDPC_SPACEMIT_RVV
  )
  target_compile_definitions(ldpc_spacemit PRIVATE NR_LDPC_SPACEMIT_RVV=1)
  add_dependencies(ldpctest ldpc_spacemit)
  add_dependencies(nr-softmodem ldpc_spacemit)
  add_dependencies(nr-uesoftmodem ldpc_spacemit)
endif()
"""
    anchor = "add_dependencies(ldpctest ldpc ldpc_orig)\n"
    if anchor not in text:
        die("CODING/CMakeLists.txt: ldpctest deps anchor not found")
    # Insert after the block of add_dependencies for ldpc
    # Place after add_subdirectory(nrSmallBlock) end — safer: after ldpc deps lines
    insert_after = (
        "add_dependencies(ldpctest ldpc ldpc_orig)\n"
        "add_dependencies(nr-softmodem ldpc ldpc_orig)\n"
        "add_dependencies(nr-uesoftmodem ldpc ldpc_orig)\n"
        "add_dependencies(nr_ulsim ldpc ldpc_orig)\n"
        "add_dependencies(nr_ulschsim ldpc ldpc_orig)\n"
        "add_dependencies(nr_dlsim ldpc ldpc_orig)\n"
        "add_dependencies(nr_dlschsim ldpc ldpc_orig)\n"
    )
    if insert_after not in text:
        die("CODING/CMakeLists.txt: dependency block not found")
    text = text.replace(insert_after, insert_after + block, 1)
    cm.write_text(text, encoding="utf-8")
    print(f"patched {cm}")


def main() -> None:
    if len(sys.argv) < 3:
        die(f"usage: {sys.argv[0]} <oai-root> <patch-root>")
    oai = Path(sys.argv[1]).resolve()
    patch = Path(sys.argv[2]).resolve()
    cn = oai / "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_cnProc.h"
    dec = oai / "openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_decoder.c"
    cm = oai / "openair1/PHY/CODING/CMakeLists.txt"
    for p in (cn, dec, cm):
        if not p.is_file():
            die(f"missing {p}")
    patch_cnproc(cn, patch / "openair1/PHY/CODING/nrLDPC_decoder_spacemit/nrLDPC_cnProc_rvv.h")
    patch_decoder(dec)
    patch_cmake(
        cm,
        patch / "common/utils/spacemit_hmp.c",
        patch / "common/utils/spacemit_hmp.h",
        oai,
    )
    print("OK")


if __name__ == "__main__":
    main()
