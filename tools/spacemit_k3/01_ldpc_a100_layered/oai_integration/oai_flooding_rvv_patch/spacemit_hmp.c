/*
 * SpacemiT K3 HMP helpers
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */
#define _GNU_SOURCE
#include "spacemit_hmp.h"

#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

bool spacemit_hmp_available(void)
{
  return access("/proc/set_ai_thread", W_OK) == 0;
}

uint64_t spacemit_rvv_vlen_bits(void)
{
#if defined(__riscv)
  uint64_t vlenb = 0;
  __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
  return vlenb * 8;
#else
  return 0;
#endif
}

bool spacemit_on_a100(void)
{
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0)
    return false;
  for (int c = 0; c < 8; c++) {
    if (CPU_ISSET(c, &set))
      return false;
  }
  for (int c = 8; c < 16; c++) {
    if (CPU_ISSET(c, &set))
      return true;
  }
  return false;
}

int spacemit_hmp_bind_ai_thread(void)
{
  const char *skip = getenv("SPACEMIT_NO_HMP");
  if (skip && skip[0] && skip[0] != '0') {
    errno = EAGAIN;
    return -1;
  }
  if (!spacemit_hmp_available()) {
    errno = ENOENT;
    return -1;
  }
  if (spacemit_on_a100())
    return 0;

  char buf[32];
  int n = snprintf(buf, sizeof(buf), "%d", (int)getpid());
  int fd = open("/proc/set_ai_thread", O_WRONLY);
  if (fd < 0)
    return -1;
  ssize_t w = write(fd, buf, (size_t)n);
  int err = errno;
  close(fd);
  if (w < 0) {
    errno = err;
    return -1;
  }

  cpu_set_t set;
  CPU_ZERO(&set);
  for (int c = 8; c < 16; c++)
    CPU_SET(c, &set);
  if (sched_setaffinity(0, sizeof(set), &set) != 0)
    return -1;
  return 0;
}
