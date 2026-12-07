/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

#ifndef F64_K3_RT_H
#define F64_K3_RT_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <unistd.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>

#include "common_oran_vec.h"

#define K3_TCM_MAP_SIZE 0x300000UL
#define K3_TCM_BLOCK    0x060000UL
#define K3_TCM_LOCK_PATH "/opt/oai/k3_port/T6p_private_workers/tcm_reservation.lock"

static inline size_t k3_rd_vlenb(void) {
    size_t v = 0;
    __asm__ volatile("csrr %0, 0xc22" : "=r"(v));
    return v;
}

static inline int k3_pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0) return -1;
    if (sched_getcpu() != cpu) return -2;
    return 0;
}

/* Pin caller to X100 cluster (cpu 0..7, VLEN=256 -> vlenb=32) */
static inline int k3_pin_x100(int cpu) {
    if (cpu < 0 || cpu >= 8) return -10;
    setenv("SPACEMIT_NO_HMP", "1", 1);
    if (k3_pin_cpu(cpu) != 0) return -1;
    if (k3_rd_vlenb() != 32u) return -3;
    return 0;
}

/* Register caller thread on A100 cluster (cpu 8..15, VLEN=1024 -> vlenb=128) */
static inline int k3_reg_a100(int cpu) {
    if (cpu < 8 || cpu >= 16) return -10;
    long tid = (long)syscall(SYS_gettid);
    int fd = open("/proc/set_ai_thread", O_WRONLY);
    if (fd < 0) return -1;
    char buf[32];
    int n = snprintf(buf, sizeof(buf), "%ld", tid);
    ssize_t wr = write(fd, buf, (size_t)n);
    close(fd);
    if (wr != (ssize_t)n) return -2;
    if (k3_pin_cpu(cpu) != 0) return -3;
    if (k3_rd_vlenb() != 128u) return -4;
    return 0;
}

typedef struct {
    int lock_fd;
    int tcm_fd;
    uint8_t *base;
} k3_tcm_t;

/* MUST ONLY BE CALLED FROM AN A100 THREAD (cpu 8..15, vlenb==128)! */
static inline int k3_tcm_open(k3_tcm_t *t) {
    if (!t) return -1;
    t->lock_fd = -1;
    t->tcm_fd = -1;
    t->base = NULL;
    int cpu = sched_getcpu();
    if (cpu < 8 || cpu >= 16 || k3_rd_vlenb() != 128u) {
        fprintf(stderr, "FATAL: k3_tcm_open refused on cpu=%d vlenb=%zu\n", cpu, k3_rd_vlenb());
        return -100;
    }
    t->lock_fd = open(K3_TCM_LOCK_PATH, O_RDWR | O_CREAT, 0666);
    if (t->lock_fd < 0) {
        t->lock_fd = open("/tmp/f64_k3_tcm.lock", O_RDWR | O_CREAT, 0666);
    }
    if (t->lock_fd < 0 || flock(t->lock_fd, LOCK_EX) != 0) {
        if (t->lock_fd >= 0) close(t->lock_fd);
        t->lock_fd = -1;
        return -2;
    }
    t->tcm_fd = open("/dev/tcm", O_RDWR);
    if (t->tcm_fd < 0) {
        flock(t->lock_fd, LOCK_UN);
        close(t->lock_fd);
        t->lock_fd = -1;
        return -3;
    }
    void *m = mmap(NULL, K3_TCM_MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, t->tcm_fd, 0);
    if (m == MAP_FAILED) {
        close(t->tcm_fd);
        flock(t->lock_fd, LOCK_UN);
        close(t->lock_fd);
        t->tcm_fd = -1;
        t->lock_fd = -1;
        return -4;
    }
    t->base = (uint8_t *)m;
    return 0;
}

static inline void k3_tcm_close(k3_tcm_t *t) {
    if (!t) return;
    if (t->base) {
        munmap(t->base, K3_TCM_MAP_SIZE);
        t->base = NULL;
    }
    if (t->tcm_fd >= 0) {
        close(t->tcm_fd);
        t->tcm_fd = -1;
    }
    if (t->lock_fd >= 0) {
        flock(t->lock_fd, LOCK_UN);
        close(t->lock_fd);
        t->lock_fd = -1;
    }
}

typedef struct {
    int fd_cyc;
    int fd_ins;
} k3_pmu_t;

static inline int k3_perf_open_one(uint64_t cfg, int group_fd) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = cfg;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    return (int)syscall(__NR_perf_event_open, &pe, 0, -1, group_fd, 0);
}

static inline int k3_pmu_open(k3_pmu_t *p) {
    p->fd_cyc = k3_perf_open_one(PERF_COUNT_HW_CPU_CYCLES, -1);
    p->fd_ins = k3_perf_open_one(PERF_COUNT_HW_INSTRUCTIONS, -1);
    return (p->fd_cyc >= 0 && p->fd_ins >= 0) ? 0 : -1;
}

static inline void k3_pmu_start(const k3_pmu_t *p) {
    if (p->fd_cyc >= 0) { ioctl(p->fd_cyc, PERF_EVENT_IOC_RESET, 0); ioctl(p->fd_cyc, PERF_EVENT_IOC_ENABLE, 0); }
    if (p->fd_ins >= 0) { ioctl(p->fd_ins, PERF_EVENT_IOC_RESET, 0); ioctl(p->fd_ins, PERF_EVENT_IOC_ENABLE, 0); }
}

static inline void k3_pmu_stop(const k3_pmu_t *p, uint64_t *cyc, uint64_t *ins) {
    if (p->fd_cyc >= 0) ioctl(p->fd_cyc, PERF_EVENT_IOC_DISABLE, 0);
    if (p->fd_ins >= 0) ioctl(p->fd_ins, PERF_EVENT_IOC_DISABLE, 0);
    uint64_t c = 0, i = 0;
    if (p->fd_cyc >= 0 && read(p->fd_cyc, &c, sizeof(c)) != (ssize_t)sizeof(c)) c = 0;
    if (p->fd_ins >= 0 && read(p->fd_ins, &i, sizeof(i)) != (ssize_t)sizeof(i)) i = 0;
    *cyc = c;
    *ins = i;
}

static inline void k3_pmu_close(k3_pmu_t *p) {
    if (p->fd_cyc >= 0) { close(p->fd_cyc); p->fd_cyc = -1; }
    if (p->fd_ins >= 0) { close(p->fd_ins); p->fd_ins = -1; }
}

static inline void k3_print_stats_json(FILE *fp, const f64_stats_t *s) {
    fprintf(fp, "{\"min_us\":%.4f,\"p50_us\":%.4f,\"mean_us\":%.4f,\"p95_us\":%.4f,\"p99_us\":%.4f,\"p999_us\":%.4f}",
            s->min_us, s->p50_us, s->mean_us, s->p95_us, s->p99_us, s->p999_us);
}

#endif /* F64_K3_RT_H */
