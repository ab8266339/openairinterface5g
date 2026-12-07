#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-CSSL-1.0
"""Extract 3GPP TS 38.212 Table 5.3.2-3 BG2 parity-check matrix from OAI nrLDPC_lut.h
and verify all 51 lifting sizes (i_LS 0..7) exact modulo Z."""
import pathlib
import re
import sys

LUT_PATH = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                        "/opt/oai/openairinterface5g/openair1/PHY/CODING/nrLDPC_decoder/nrLDPC_lut.h")
lut = LUT_PATH.read_text(encoding="utf-8")

def parse_2d(name):
    m = re.search(rf"{name}\[\d+\]\[\d+\]\s*=\s*\{{(.*?)\}};", lut, re.S)
    assert m, f"missing {name}"
    rows = re.findall(r"\{([^}]*)\}", m.group(1))
    return [[int(x.strip()) for x in r.split(",") if x.strip()] for r in rows]

cngs = [3, 4, 5, 6, 8, 10]
max_zs = [256, 384, 320, 224, 288, 352, 208, 240]
all_sets = [
    [2, 4, 8, 16, 32, 64, 128, 256],
    [3, 6, 12, 24, 48, 96, 192, 384],
    [5, 10, 20, 40, 80, 160, 320],
    [7, 14, 28, 56, 112, 224],
    [9, 18, 36, 72, 144, 288],
    [11, 22, 44, 88, 176, 352],
    [13, 26, 52, 104, 208],
    [15, 30, 60, 120, 240],
]

rows_raw = []
for d in cngs:
    cols_2d = parse_2d(f"posBnInCnProcBuf_BG2_CNG{d}")
    nrows = len(cols_2d[0])
    sh_by_ils = [parse_2d(f"circShift_BG2_Z{z}_CNG{d}") for z in max_zs]
    for ils, zlist in enumerate(all_sets):
        for z in zlist:
            sh_z = parse_2d(f"circShift_BG2_Z{z}_CNG{d}")
            for e in range(d):
                for r in range(nrows):
                    assert sh_z[e][r] == sh_by_ils[ils][e][r] % z
    for r in range(nrows):
        edges = sorted(
            [(cols_2d[e][r], [sh_by_ils[ils][e][r] for ils in range(8)]) for e in range(d)],
            key=lambda x: x[0],
        )
        rows_raw.append(edges)

core = [r for r in rows_raw if max(c for c, _ in r) <= 13]
ext = [r for r in rows_raw if max(c for c, _ in r) >= 14]
assert len(core) == 4 and len(ext) == 38

core_map = {}
for r in core:
    p = tuple(sorted(c for c, _ in r if c >= 10))
    if p == (10, 11):
        core_map[0] = r
    elif p == (11, 12):
        core_map[1] = r
    elif p == (10, 12, 13):
        core_map[2] = r
    elif p == (10, 13):
        core_map[3] = r
    else:
        raise RuntimeError(f"Unexpected core parity cols: {p}")

ordered = [core_map[i] for i in range(4)]
ext_map = {max(c for c, _ in r) - 10: r for r in ext}
for r_idx in range(4, 42):
    ordered.append(ext_map[r_idx])

assert len(ordered) == 42
row_ptr = [0]
col_idx = []
shifts = [[] for _ in range(8)]
for r in ordered:
    for c, sh in r:
        col_idx.append(c)
        for ils in range(8):
            shifts[ils].append(sh[ils])
    row_ptr.append(len(col_idx))

assert len(col_idx) == 197

def fmt_arr(vals, per_line=20):
    return ",\n".join(
        "    " + ", ".join(str(v) for v in vals[i:i + per_line])
        for i in range(0, len(vals), per_line)
    )

out = [
    "/* Auto-generated from OAI nrLDPC_lut.h (3GPP TS 38.212 Table 5.3.2-3 BG2, all 51 Z verified exact mod Z) */",
    "#ifndef F64_3GPP_BG2_TABLES_H",
    "#define F64_3GPP_BG2_TABLES_H",
    "#include <stdint.h>",
    "#include <stddef.h>",
    "#include <string.h>",
    "",
    "#define F64_BG2_ROWS    42",
    "#define F64_BG2_COLS    52",
    "#define F64_BG2_KB      10",
    "#define F64_BG2_EDGES   197",
    "#define F64_BG2_MAX_DEG 10",
    "",
    "static const uint16_t f64_bg2_row_ptr[43] = {",
    "    " + ", ".join(str(x) for x in row_ptr),
    "};",
    "",
    "static const uint8_t f64_bg2_col_idx[197] = {",
    fmt_arr(col_idx, 20),
    "};",
    "",
    "static const uint16_t f64_bg2_shifts[8][197] = {",
]
for ils in range(8):
    out.append("  {")
    out.append(fmt_arr(shifts[ils], 20))
    out.append("  }" + ("," if ils < 7 else ""))
out.append("};")
out.append("")
out.append("""static inline int f64_bg2_ils_for_z(int z) {
    static const int sets[8][8] = {
        {2, 4, 8, 16, 32, 64, 128, 256},
        {3, 6, 12, 24, 48, 96, 192, 384},
        {5, 10, 20, 40, 80, 160, 320, -1},
        {7, 14, 28, 56, 112, 224, -1, -1},
        {9, 18, 36, 72, 144, 288, -1, -1},
        {11, 22, 44, 88, 176, 352, -1, -1},
        {13, 26, 52, 104, 208, -1, -1, -1},
        {15, 30, 60, 120, 240, -1, -1, -1}
    };
    for (int s = 0; s < 8; s++)
        for (int k = 0; k < 8; k++)
            if (sets[s][k] == z) return s;
    return -1;
}

/* Exact 3GPP TS 38.212 BG2 systematic encoder: code_52z has length 52*Z (0 or 1 per byte) */
static inline int f64_bg2_encode_bits(int z, const uint8_t *msg_10z, uint8_t *code_52z) {
    int ils = f64_bg2_ils_for_z(z);
    if (ils < 0 || z <= 0 || z > 384) return -1;
    memset(code_52z, 0, (size_t)(52 * z));
    memcpy(code_52z, msg_10z, (size_t)(10 * z));

    uint8_t srow[4][384];
    memset(srow, 0, sizeof(srow));
    int sh_r0_p0 = 0, sh_r2_p0 = 0, sh_r3_p0 = 0;
    for (int r = 0; r < 4; r++) {
        for (int e = f64_bg2_row_ptr[r]; e < f64_bg2_row_ptr[r + 1]; e++) {
            int c = f64_bg2_col_idx[e];
            int sh = f64_bg2_shifts[ils][e] % z;
            if (c < 10) {
                const uint8_t *src = code_52z + c * z;
                for (int k = 0; k < z; k++)
                    srow[r][k] ^= src[(k + sh) % z];
            } else if (c == 10) {
                if (r == 0) sh_r0_p0 = sh;
                else if (r == 2) sh_r2_p0 = sh;
                else if (r == 3) sh_r3_p0 = sh;
            }
        }
    }
    uint8_t *p0 = code_52z + 10 * z;
    uint8_t *p1 = code_52z + 11 * z;
    uint8_t *p2 = code_52z + 12 * z;
    uint8_t *p3 = code_52z + 13 * z;
    for (int k = 0; k < z; k++) {
        uint8_t acc = srow[0][k] ^ srow[1][k] ^ srow[2][k] ^ srow[3][k];
        p0[(k + sh_r2_p0) % z] = acc;
    }
    for (int k = 0; k < z; k++) {
        p1[k] = srow[0][k] ^ p0[(k + sh_r0_p0) % z];
        p3[k] = srow[3][k] ^ p0[(k + sh_r3_p0) % z];
    }
    for (int k = 0; k < z; k++) {
        p2[k] = srow[1][k] ^ p1[k];
    }
    for (int r = 4; r < 42; r++) {
        uint8_t *ext = code_52z + (10 + r) * z;
        for (int e = f64_bg2_row_ptr[r]; e < f64_bg2_row_ptr[r + 1]; e++) {
            int c = f64_bg2_col_idx[e];
            if (c == 10 + r) continue;
            int sh = f64_bg2_shifts[ils][e] % z;
            const uint8_t *src = code_52z + c * z;
            for (int k = 0; k < z; k++)
                ext[k] ^= src[(k + sh) % z];
        }
    }
    return 0;
}

static inline int f64_bg2_check_syndrome(int z, const uint8_t *code_52z) {
    int ils = f64_bg2_ils_for_z(z);
    if (ils < 0) return -1;
    int bad = 0;
    for (int r = 0; r < 42; r++) {
        for (int k = 0; k < z; k++) {
            uint8_t acc = 0;
            for (int e = f64_bg2_row_ptr[r]; e < f64_bg2_row_ptr[r + 1]; e++) {
                int c = f64_bg2_col_idx[e];
                int sh = f64_bg2_shifts[ils][e] % z;
                acc ^= code_52z[c * z + ((k + sh) % z)];
            }
            if (acc != 0) bad++;
        }
    }
    return bad;
}

#endif /* F64_3GPP_BG2_TABLES_H */""")

text = "\n".join(out) + "\n"
if len(sys.argv) > 2:
    pathlib.Path(sys.argv[2]).write_text(text, encoding="utf-8", newline="\n")
    print(f"WROTE {sys.argv[2]} ({len(text)} bytes)")
else:
    sys.stdout.write(text)
