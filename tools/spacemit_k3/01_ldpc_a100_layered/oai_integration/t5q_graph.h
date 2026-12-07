/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef T5Q_GRAPH_H
#define T5Q_GRAPH_H
#include "t5q_protocol.h"

#include <stdio.h>

typedef struct t5q_edge {
  uint16_t col;
  uint16_t shift;
} t5q_edge;

typedef struct t5q_layer {
  uint8_t deg;
  uint8_t standard_row;
  t5q_edge e[T5Q_MAX_DEG];
} t5q_layer;

typedef struct t5q_graph {
  int z;
  int ils;
  int nedges;
  t5q_layer legacy[T5Q_ROW];
  t5q_layer standard[T5Q_ROW];
} t5q_graph;

typedef struct t5q_graphs {
  t5q_graph g[4];
  t5q_layer header384[T5Q_ROW];
} t5q_graphs;

int t5q_graph_load(const char *csv_path, const char *legacy_header, t5q_graphs *out,
                   char *err, int err_cap);
int t5q_graph_write(const t5q_graphs *gs, FILE *f);
int t5q_graph_compare_text(const t5q_graphs *gs, const char *path, char *err, int err_cap);
const t5q_graph *t5q_graph_by_z(const t5q_graphs *gs, int z);
int t5q_graph_reject_z384_reuse(const t5q_graphs *gs, char *err, int err_cap);

#endif
