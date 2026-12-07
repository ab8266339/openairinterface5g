/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/* Private benchmark queue. One op holds eight real 1024-point streams, each
   drawn from a decimation of a complete 4096-sample antenna symbol. */
enum { HWOPS=28, STREAM_BYTES=8*1024*4 };
static uint16_t probe_q;
static struct rte_bbdev_fft_op *probe_ops[HWOPS];
static struct rte_mempool *fft_ops_pool,*fft_data_pool;
extern void rx_fft_register(uint32_t *input[], uint32_t *output[], int (*execute)(void));
static int hw_run(void){
  unsigned sent=0,done=0;
  uint64_t deadline=rte_get_timer_cycles()+rte_get_timer_hz()/2;
  struct rte_bbdev_fft_op *completed[HWOPS];
  for(int i=0;i<HWOPS;i++) probe_ops[i]->status=0;
  while(done<HWOPS){
    if(sent<HWOPS)sent+=rte_bbdev_enqueue_fft_ops(active_dev.dev_id,probe_q,probe_ops+sent,HWOPS-sent);
    if(done<sent)done+=rte_bbdev_dequeue_fft_ops(active_dev.dev_id,probe_q,completed+done,sent-done);
    if(rte_get_timer_cycles()>deadline){fprintf(stderr,"FFT_PROBE_TIMEOUT %u/%u\n",done,sent);return -1;}
    rte_pause();
  }
  for(int i=0;i<HWOPS;i++)if(completed[i]->status!=0){fprintf(stderr,"FFT_PROBE_STATUS %d\n",completed[i]->status);return -1;}
  return 0;
}
static void probe_buffers(void){
  int socket=active_dev.info.socket_id;
  fft_ops_pool=rte_bbdev_op_pool_create("r261_fft_ops",RTE_BBDEV_OP_FFT,63,0,socket);
  fft_data_pool=rte_pktmbuf_pool_create("r261_fft_io",127,0,0,STREAM_BYTES+RTE_PKTMBUF_HEADROOM,socket);
  AssertFatal(fft_ops_pool && fft_data_pool,"FFT pool allocation");
  AssertFatal(!rte_bbdev_fft_op_alloc_bulk(fft_ops_pool,probe_ops,HWOPS),"FFT op allocation");
  uint32_t *in[HWOPS],*out[HWOPS];
  for(int i=0;i<HWOPS;i++){
    struct rte_bbdev_op_fft *f=&probe_ops[i]->fft;
    memset(f,0,sizeof(*f));
    f->base_input.data=rte_pktmbuf_alloc(fft_data_pool); f->base_output.data=rte_pktmbuf_alloc(fft_data_pool);
    AssertFatal(f->base_input.data && f->base_output.data,"FFT data allocation");
    in[i]=(uint32_t *)rte_pktmbuf_append(f->base_input.data,STREAM_BYTES);
    out[i]=(uint32_t *)rte_pktmbuf_append(f->base_output.data,STREAM_BYTES);
    AssertFatal(in[i] && out[i],"FFT data bounds");
    f->base_input.length=STREAM_BYTES; f->base_output.length=STREAM_BYTES;
    f->op_flags=RTE_BBDEV_FFT_IDFT_BYPASS|RTE_BBDEV_FFT_WINDOWING_BYPASS;
    f->input_sequence_size=f->output_sequence_size=1024; f->cs_bitmap=1; f->num_antennas_log2=3;
    f->idft_log2=f->dft_log2=10; f->idft_shift=0; f->dft_shift=5;
  }
  rx_fft_register(in,out,hw_run);
}
static void free_probe_buffers(void){
  if(!fft_ops_pool)return;
  for(int i=0;i<HWOPS;i++){
    rte_pktmbuf_free(probe_ops[i]->fft.base_input.data);
    rte_pktmbuf_free(probe_ops[i]->fft.base_output.data);
  }
  rte_bbdev_fft_op_free_bulk(probe_ops,HWOPS);
  rte_mempool_free(fft_ops_pool); rte_mempool_free(fft_data_pool);
}

