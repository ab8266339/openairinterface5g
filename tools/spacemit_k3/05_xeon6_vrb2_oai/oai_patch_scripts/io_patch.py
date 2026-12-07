# SPDX-License-Identifier: LicenseRef-CSSL-1.0

import shutil
def apply(pkg,c):
    shutil.copyfile(pkg/'fast_io.inc',c/'fast_io.inc')
    p=c/'fft_probe.inc';s=p.read_text()
    a='static void pack_fft(void *arg){'
    assert s.count(a)==1
    s=s.replace(a,'#include "fast_io.inc"\n'+a+'\n  if(getenv("RX_FAST_IO")){pack_contiguous(arg);return;}')
    a='if(getenv("R261_RADIX_COMBINE"))radix4_combine(arg);'
    assert s.count(a)==1
    s=s.replace(a,'if(getenv("RX_FAST_IO"))combine_streams(arg);else '+a)
    p.write_text(s)


    shutil.copyfile(pkg/'lane_stream.inc',c/'lane_stream.inc')
    p=c/'batch.inc';s=p.read_text().replace('static void pipeline_slot(', '#include "lane_stream.inc"\nstatic void pipeline_slot(')
    s=s.replace('  uint64_t start=ns_now()', '  if(pipeline_mode==4){stream_slot(jobs,e,n);return;}\n  uint64_t start=ns_now()')
    p.write_text(s)
    p=c/'fft_probe.inc';p.write_text(p.read_text().replace('pipeline_mode<=3','pipeline_mode<=4'))