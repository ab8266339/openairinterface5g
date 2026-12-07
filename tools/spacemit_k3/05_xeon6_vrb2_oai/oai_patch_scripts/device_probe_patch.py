# SPDX-License-Identifier: LicenseRef-CSSL-1.0

import shutil
def apply(pkg,c):
    for n in ('fft_probe.inc','fft_queue.inc'):shutil.copyfile(pkg/n,c/n)
    p=c/'fp16_fft.c';s=p.read_text().replace('void fp16_front(', '#include "fft_probe.inc"\nvoid fp16_front(')
    a='  for(int s=0;s<NSYM;s++) if(used[s]) rx_fft_count+=NANT;'
    assert s.count(a)==1;s=s.replace(a,'  if(getenv("R261_HW_PROBE"))run_fft_probe(jobs);\n'+a)
    p.write_text(s)
    p=c/'nrLDPC_coding_aal.c';s=p.read_text()
    a='  ret = rte_bbdev_setup_queues(dev_id, nb_queues, active_dev.info.socket_id);'
    assert s.count(a)==1
    s=s.replace(a,'''  if(getenv("R261_HW_PROBE")){
    const struct rte_bbdev_op_cap *cap=active_dev.info.drv.capabilities;
    for(;cap->type!=RTE_BBDEV_OP_NONE;cap++){
      if(cap->type==RTE_BBDEV_OP_FFT){
        uint32_t flags=cap->cap.fft.capability_flags;
        uint32_t need=RTE_BBDEV_FFT_IDFT_BYPASS|RTE_BBDEV_FFT_WINDOWING_BYPASS;
        printf("FFT_CAP flags=%x required=%x buffers=%u,%u windows=%u max_q=%u\\n",flags,need,cap->cap.fft.num_buffers_src,cap->cap.fft.num_buffers_dst,cap->cap.fft.fft_windows_num,active_dev.info.drv.max_num_queues);
        if((flags&need)==need && active_dev.info.drv.max_num_queues>=3)nb_queues=3;
        break;
      }
    }
  }
'''+a)
    a='  active_dev.nb_queues = 2;';assert s.count(a)==1
    s=s.replace(a,'''  if(getenv("R261_HW_PROBE") && nb_queues==3){
    qconf.op_type=RTE_BBDEV_OP_FFT; qconf.priority=0;
    int rc=rte_bbdev_queue_configure(dev_id,2,&qconf);
    printf("FFT_QUEUE dev=%u q=2 rc=%d\\n",dev_id,rc);
    if(!rc)probe_q=2;
  }
'''+a)
    a='static int add_dev(';assert s.count(a)==1;s=s.replace(a,'#include "fft_queue.inc"\n'+a)
    a='  op_params->num_lcores = 1;';assert s.count(a)==1;s=s.replace(a,'  if(probe_q==2)probe_buffers();\n'+a)
    a='  free(active_dev.harq_buffers);';assert s.count(a)==1;s=s.replace(a,'  free_probe_buffers();\n'+a)
    p.write_text(s)

