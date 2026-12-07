# SPDX-License-Identifier: LicenseRef-CSSL-1.0

import shutil
def apply(pkg,c):
    for name in ('queue_split.inc','batch.inc'): shutil.copyfile(pkg/name,c/name)
    p=c/'fft_queue.inc';s=p.read_text().replace('static void probe_buffers(void){','#include "queue_split.inc"\nstatic void probe_buffers(void){').replace('  rx_fft_register(in,out,hw_run);','  rx_fft_register(in,out,hw_run);\n  rx_fft_pipeline_register(submit_range,await_range,completion_poll);');p.write_text(s)
    p=c/'fft_probe.inc';s=p.read_text().replace('struct antenna_job *source;','struct antenna_job *source;int lo,hi,extra_lo,extra_hi;')
    s=s.replace('for(int s=0;s<14;s++)for(int r=0;r<4;r++){','for(int s=job->lo;s<job->hi;s++)for(int r=0;r<4;r++){')
    s=s.replace('for(int s=0;s<NSYM;s++){\n    const c16_t *src[4];','for(int s=job->lo;s<job->hi;s++){\n    const c16_t *src[4];')
    s=s.replace('if(hw_live)for(int s=0;s<NSYM;s++)','if(hw_live)for(int s=job->lo;s<job->hi;s++)')
    s=s.replace('static void run_fft_probe(', '#include "batch.inc"\nstatic void run_fft_probe(')
    s=s.replace('  if(!fft_trials){','''  if(!fft_trials){
    pipeline_mode=getenv("RX_PIPE_MODE")?atoi(getenv("RX_PIPE_MODE")):0;
    pipeline_width=getenv("RX_PIPE_WIDTH")?atoi(getenv("RX_PIPE_WIDTH")):7;
    detailed=getenv("RX_PIPE_OBSERVE")!=NULL;
    AssertFatal(pipeline_mode>=0 && pipeline_mode<=3 && pipeline_width>=1 && pipeline_width<14,"batch configuration");''')
    s=s.replace('(struct fft_probe_job){i,sources};','(struct fft_probe_job){i,sources,0,NSYM,0,0};\n  if(pipeline_mode){pipeline_slot(jobs);return;}')
    s=s.replace('  if(!fft_trials)return;','  if(!fft_trials)return;\n  flush_events();')
    p.write_text(s)

