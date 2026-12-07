/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#include "t5q_graph.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *err, int cap, const char *msg) {
  int i = 0;
  if (!err || cap <= 0)
    return;
  while (msg[i] && i + 1 < cap) {
    err[i] = msg[i];
    i++;
  }
  err[i] = 0;
}

static int parse_i(const char *s, int *out) {
  int v = 0;
  int any = 0;
  if (!s || !*s)
    return -1;
  while (*s) {
    if (*s < '0' || *s > '9')
      return -1;
    v = v * 10 + (*s - '0');
    any = 1;
    s++;
  }
  if (!any)
    return -1;
  *out = v;
  return 0;
}

static void strip(char *s) {
  int n = (int)strlen(s);
  while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' '))
    s[--n] = 0;
}

static int split_semi(char *line, char *field[10]) {
  int n = 0;
  char *p = line;
  field[n++] = p;
  while (*p && n < 10) {
    if (*p == ';') {
      *p = 0;
      field[n++] = p + 1;
    }
    p++;
  }
  return n;
}

typedef struct csv_edge {
  int col;
  int shift[8];
} csv_edge;

typedef struct csv_row {
  int deg;
  csv_edge e[T5Q_MAX_DEG];
} csv_row;

static int load_csv(const char *path, csv_row rows[T5Q_ROW], char *err, int err_cap) {
  FILE *f = fopen(path, "rb");
  char line[512];
  int line_no = 0;
  int cur = -1;
  int edges = 0;
  int r;
  if (!f) {
    set_err(err, err_cap, "csv open");
    return -1;
  }
  memset(rows, 0, sizeof(csv_row) * T5Q_ROW);
  while (fgets(line, sizeof line, f)) {
    char *field[10];
    int nfield;
    int col;
    int s;
    line_no++;
    strip(line);
    if (line_no <= 2)
      continue;
    if (!line[0] && !strchr(line, ';'))
      continue;
    if (!line[0] && line_no > 2 && !memchr(line, ';', strlen(line) + 1))
      continue;
    nfield = split_semi(line, field);
    if (nfield != 10) {
      fclose(f);
      set_err(err, err_cap, "csv columns");
      return -1;
    }
    if (field[0][0]) {
      if (parse_i(field[0], &cur) != 0 || cur < 0 || cur >= T5Q_ROW) {
        fclose(f);
        set_err(err, err_cap, "csv row");
        return -1;
      }
    }
    if (cur < 0) {
      fclose(f);
      set_err(err, err_cap, "csv row inherit");
      return -1;
    }
    if (parse_i(field[1], &col) != 0 || col < 0 || col >= T5Q_COL) {
      fclose(f);
      set_err(err, err_cap, "csv col");
      return -1;
    }
    if (rows[cur].deg >= T5Q_MAX_DEG) {
      fclose(f);
      set_err(err, err_cap, "csv degree");
      return -1;
    }
    rows[cur].e[rows[cur].deg].col = col;
    for (s = 0; s < 8; s++) {
      int sh;
      if (parse_i(field[2 + s], &sh) != 0 || sh < 0) {
        fclose(f);
        set_err(err, err_cap, "csv shift");
        return -1;
      }
      rows[cur].e[rows[cur].deg].shift[s] = sh;
    }
    rows[cur].deg++;
    edges++;
  }
  fclose(f);
  if (edges != T5Q_EDGES) {
    set_err(err, err_cap, "csv edge count");
    return -1;
  }
  for (r = 0; r < T5Q_ROW; r++) {
    int a, b;
    if (rows[r].deg < 2) {
      set_err(err, err_cap, "csv empty row");
      return -1;
    }
    for (a = 0; a < rows[r].deg; a++) {
      for (b = a + 1; b < rows[r].deg; b++) {
        if (rows[r].e[a].col == rows[r].e[b].col) {
          set_err(err, err_cap, "csv duplicate col");
          return -1;
        }
      }
    }
  }
  return 0;
}

static int load_header(const char *path, t5q_layer rows[T5Q_ROW], char *err, int err_cap) {
  FILE *f = fopen(path, "rb");
  char line[1024];
  int nrow = 0;
  if (!f) {
    set_err(err, err_cap, "legacy header open");
    return -1;
  }
  memset(rows, 0, sizeof(t5q_layer) * T5Q_ROW);
  while (fgets(line, sizeof line, f)) {
    int vals[80];
    int nval = 0;
    int i = 0;
    int deg;
    int e;
    if (!strstr(line, "{{"))
      continue;
    while (line[i] && nval < 80) {
      if (line[i] >= '0' && line[i] <= '9') {
        int v = 0;
        while (line[i] >= '0' && line[i] <= '9') {
          v = v * 10 + (line[i] - '0');
          i++;
        }
        vals[nval++] = v;
      } else {
        i++;
      }
    }
    if (nval < 1 || nrow >= T5Q_ROW) {
      fclose(f);
      set_err(err, err_cap, "legacy header row");
      return -1;
    }
    deg = vals[0];
    if (deg < 2 || deg > T5Q_MAX_DEG || nval < 1 + 2 * deg) {
      fclose(f);
      set_err(err, err_cap, "legacy header degree");
      return -1;
    }
    rows[nrow].deg = (uint8_t)deg;
    for (e = 0; e < deg; e++) {
      int col = vals[1 + 2 * e];
      int sh = vals[2 + 2 * e];
      int f2;
      if (col < 0 || col >= T5Q_COL || sh < 0 || sh >= 384) {
        fclose(f);
        set_err(err, err_cap, "legacy header range");
        return -1;
      }
      for (f2 = 0; f2 < e; f2++) {
        if (rows[nrow].e[f2].col == (uint16_t)col) {
          fclose(f);
          set_err(err, err_cap, "legacy header duplicate");
          return -1;
        }
      }
      rows[nrow].e[e].col = (uint16_t)col;
      rows[nrow].e[e].shift = (uint16_t)sh;
    }
    nrow++;
  }
  fclose(f);
  if (nrow != T5Q_ROW) {
    set_err(err, err_cap, "legacy header count");
    return -1;
  }
  return 0;
}

static int same_set(const t5q_layer *a, const t5q_layer *b) {
  int i, j;
  if (a->deg != b->deg)
    return 0;
  for (i = 0; i < a->deg; i++) {
    int found = 0;
    for (j = 0; j < b->deg; j++) {
      if (a->e[i].col == b->e[j].col && a->e[i].shift == b->e[j].shift)
        found = 1;
    }
    if (!found)
      return 0;
  }
  return 1;
}

static void lift_row(const csv_row *src, int ils, int z, t5q_layer *dst) {
  int e;
  dst->deg = (uint8_t)src->deg;
  dst->standard_row = 0;
  for (e = 0; e < src->deg; e++) {
    dst->e[e].col = (uint16_t)src->e[e].col;
    dst->e[e].shift = (uint16_t)(src->e[e].shift[ils] % z);
  }
}

static int find_shift(const t5q_layer *row, int col, int *shift) {
  int e;
  int n = 0;
  for (e = 0; e < row->deg; e++) {
    if (row->e[e].col == (uint16_t)col) {
      *shift = row->e[e].shift;
      n++;
    }
  }
  return n == 1 ? 0 : -1;
}

int t5q_graph_load(const char *csv_path, const char *legacy_header, t5q_graphs *out,
                   char *err, int err_cap) {
  csv_row table[T5Q_ROW];
  t5q_layer lifted384[T5Q_ROW];
  int perm[T5Q_ROW];
  int zi;
  int r;
  const int zs[4] = {224, 288, 352, 384};
  if (!out)
    return -1;
  memset(out, 0, sizeof *out);
  if (load_csv(csv_path, table, err, err_cap) != 0)
    return -1;
  if (load_header(legacy_header, out->header384, err, err_cap) != 0)
    return -1;
  for (r = 0; r < T5Q_ROW; r++)
    lift_row(&table[r], 1, 384, &lifted384[r]);
  for (r = 0; r < T5Q_ROW; r++) {
    int match = -1;
    int s;
    for (s = 0; s < T5Q_ROW; s++) {
      if (same_set(&out->header384[r], &lifted384[s])) {
        if (match >= 0) {
          set_err(err, err_cap, "ambiguous row signature");
          return -1;
        }
        match = s;
      }
    }
    if (match < 0) {
      set_err(err, err_cap, "legacy row missing from csv");
      return -1;
    }
    perm[r] = match;
  }
  {
    int seen[T5Q_ROW];
    memset(seen, 0, sizeof seen);
    for (r = 0; r < T5Q_ROW; r++) {
      if (perm[r] < 0 || perm[r] >= T5Q_ROW || seen[perm[r]]) {
        set_err(err, err_cap, "permutation");
        return -1;
      }
      seen[perm[r]] = 1;
    }
  }
  for (zi = 0; zi < 4; zi++) {
    t5q_graph *g = &out->g[zi];
    int z = zs[zi];
    int ils = t5q_ils_of_z(z);
    int edges = 0;
    t5q_layer lifted[T5Q_ROW];
    g->z = z;
    g->ils = ils;
    if (ils < 0) {
      set_err(err, err_cap, "ils");
      return -1;
    }
    for (r = 0; r < T5Q_ROW; r++) {
      lift_row(&table[r], ils, z, &lifted[r]);
      lifted[r].standard_row = (uint8_t)r;
      g->standard[r] = lifted[r];
    }
    for (r = 0; r < T5Q_ROW; r++) {
      int e;
      int std = perm[r];
      g->legacy[r].deg = out->header384[r].deg;
      g->legacy[r].standard_row = (uint8_t)std;
      if (g->legacy[r].deg != lifted[std].deg) {
        set_err(err, err_cap, "degree mismatch");
        return -1;
      }
      for (e = 0; e < g->legacy[r].deg; e++) {
        int col = out->header384[r].e[e].col;
        int sh = 0;
        if (find_shift(&lifted[std], col, &sh) != 0) {
          set_err(err, err_cap, "legacy column missing");
          return -1;
        }
        g->legacy[r].e[e].col = (uint16_t)col;
        g->legacy[r].e[e].shift = (uint16_t)sh;
        if (z == 384 && sh != (int)out->header384[r].e[e].shift) {
          set_err(err, err_cap, "z384 shift mismatch");
          return -1;
        }
      }
      edges += g->legacy[r].deg;
    }
    g->nedges = edges;
    if (edges != T5Q_EDGES) {
      set_err(err, err_cap, "lifted edge count");
      return -1;
    }
  }
  return t5q_graph_reject_z384_reuse(out, err, err_cap);
}

int t5q_graph_reject_z384_reuse(const t5q_graphs *gs, char *err, int err_cap) {
  int gi;
  for (gi = 0; gi < 4; gi++) {
    const t5q_graph *g = &gs->g[gi];
    int diff = 0;
    int r, e;
    if (g->z == 384)
      continue;
    for (r = 0; r < T5Q_ROW; r++) {
      for (e = 0; e < g->legacy[r].deg; e++) {
        int wrapped = (int)gs->header384[r].e[e].shift % g->z;
        if ((int)g->legacy[r].e[e].shift != wrapped)
          diff++;
      }
    }
    if (diff == 0) {
      set_err(err, err_cap, "lift reused z384 modulo z");
      return -1;
    }
  }
  return 0;
}

const t5q_graph *t5q_graph_by_z(const t5q_graphs *gs, int z) {
  int i;
  if (!gs)
    return NULL;
  for (i = 0; i < 4; i++) {
    if (gs->g[i].z == z)
      return &gs->g[i];
  }
  return NULL;
}

static int write_one(const t5q_graph *g, FILE *f) {
  int r, e;
  if (fprintf(f, "Z %d\niLS %d\nEDGES %d\nCOLS %d\n", g->z, g->ils, g->nedges, T5Q_COL) < 0)
    return -1;
  for (r = 0; r < T5Q_ROW; r++) {
    if (fprintf(f, "P %d %d\n", r, g->legacy[r].standard_row) < 0)
      return -1;
  }
  for (r = 0; r < T5Q_ROW; r++) {
    if (fprintf(f, "L %d S %d D %d E", r, g->legacy[r].standard_row, g->legacy[r].deg) < 0)
      return -1;
    for (e = 0; e < g->legacy[r].deg; e++) {
      if (fprintf(f, " %u:%u", g->legacy[r].e[e].col, g->legacy[r].e[e].shift) < 0)
        return -1;
    }
    if (fprintf(f, "\n") < 0)
      return -1;
  }
  return 0;
}

int t5q_graph_write(const t5q_graphs *gs, FILE *f) {
  int i;
  if (fprintf(f, "T5Q_EDGES_V1\n") < 0)
    return -1;
  for (i = 0; i < 4; i++) {
    if (write_one(&gs->g[i], f) != 0)
      return -1;
  }
  return 0;
}

int t5q_graph_compare_text(const t5q_graphs *gs, const char *path, char *err, int err_cap) {
  FILE *mem = tmpfile();
  FILE *in;
  char abuf[1024];
  char bbuf[1024];
  int line = 0;
  if (!mem) {
    set_err(err, err_cap, "tmpfile");
    return -1;
  }
  if (t5q_graph_write(gs, mem) != 0) {
    fclose(mem);
    set_err(err, err_cap, "write edges");
    return -1;
  }
  rewind(mem);
  in = fopen(path, "rb");
  if (!in) {
    fclose(mem);
    set_err(err, err_cap, "validator edges open");
    return -1;
  }
  while (fgets(abuf, sizeof abuf, mem)) {
    line++;
    if (!fgets(bbuf, sizeof bbuf, in)) {
      fclose(mem);
      fclose(in);
      set_err(err, err_cap, "validator edges short");
      return -1;
    }
    strip(abuf);
    strip(bbuf);
    if (strcmp(abuf, bbuf) != 0) {
      fclose(mem);
      fclose(in);
      set_err(err, err_cap, "validator edges mismatch");
      return -1;
    }
  }
  if (fgets(bbuf, sizeof bbuf, in)) {
    fclose(mem);
    fclose(in);
    set_err(err, err_cap, "validator edges long");
    return -1;
  }
  fclose(mem);
  fclose(in);
  (void)line;
  return 0;
}
