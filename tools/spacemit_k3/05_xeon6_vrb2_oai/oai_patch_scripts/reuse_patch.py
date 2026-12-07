# SPDX-License-Identifier: LicenseRef-CSSL-1.0

"""Profile-limited reuse of decoder mbufs and direct HARQ DMA on new data."""
def apply(c):
    p=c/'nrLDPC_coding_aal.c'
    s=p.read_text()
    def replace(a,b):
        nonlocal s
        if s.count(a)!=1: raise ValueError(a)
        s=s.replace(a,b)
    anchor='static int init_op_data_objs_dec('
    # One decoder under decode_mutex. Each process owns one VF for the benchmark.
    replace(anchor,'''static struct rte_bbdev_op_data retained[DATA_NUM_TYPES][34];
static int retained_ready;
static unsigned reused_slots, harq_direct_ops;
'''+anchor)
    anchor='      // retrieve corresponding HARQ buffers from previous iteration'
    idx=s.index(anchor); end=s.index('      }',idx)
    block=s[idx:end]
    s=s[:idx]+block+'''        if(getenv("R261_REUSE") && p->d_to_be_cleared){
          struct rte_bbdev_op_data dest=active_dev.harq_buffers[pruned_segment_offset];
          AssertFatal(!(ops[j]->ldpc_dec.op_flags & RTE_BBDEV_LDPC_HQ_COMBINE_IN_ENABLE),"live HARQ input");
          rte_pktmbuf_reset(dest.data);
          dest.offset=0; dest.length=0;
          ops[j]->ldpc_dec.harq_combined_output=dest;
          harq_direct_ops++;
        }
'''+s[end:]
    replace('        rte_memcpy(data_dst, data_src, harq_output->length);',
            '        if(m_src!=m_dst) rte_memcpy(data_dst,data_src,harq_output->length);')
    anchor='    ret = allocate_buffers_on_socket(queue_ops[type], num_segments * sizeof(struct rte_bbdev_op_data), socket_id);'
    i=s.index(anchor,s.index('int32_t nrLDPC_coding_decoder('))
    s=s[:i]+'''    if(getenv("R261_REUSE")){
      AssertFatal(direct && num_segments==34 && nrLDPC_slot_decoding_parameters->nb_TBs==1 && active_dev.num_harq_codeblock>=34,"unexpected reuse geometry");
      *queue_ops[type]=retained[type]; ret=0;
      if(retained_ready){
        nrLDPC_TB_decoding_parameters_t *tb=&nrLDPC_slot_decoding_parameters->TBs[0];
        for(int j=0;j<34;j++){
          struct rte_bbdev_op_data *desc=&retained[type][j];
          rte_pktmbuf_reset(desc->data); desc->length=0; desc->offset=0;
          if(type==DATA_INPUT){
            unsigned bytes=j<tb->first_rE2?tb->E:tb->E2;
            AssertFatal(rte_pktmbuf_append(desc->data,bytes)!=NULL,"retained mbuf capacity");
            desc->length=bytes;
          }
        }
        continue;
      }
    } else
'''+s[i:]
    marker='  if(direct){\n    AssertFatal(nrLDPC_slot_decoding_parameters'
    replace(marker,'  if(getenv("R261_REUSE")){ reused_slots+=retained_ready; retained_ready=1; }\n'+marker)
    marker='  for (enum op_data_type type = DATA_INPUT; type < DATA_NUM_TYPES; ++type) {\n    for (int segment'
    i=s.index(marker,s.index('int32_t nrLDPC_coding_decoder('));s=s[:i]+'  if(!getenv("R261_REUSE"))\n'+s[i:]
    replace('  r261_flush();','''  r261_flush();
  fprintf(stderr,"RX_REUSE slots=%u harq_direct_ops=%u\\n",reused_slots,harq_direct_ops);
  if(retained_ready){
    for(int t=DATA_INPUT;t<DATA_NUM_TYPES;t++)
      for(int j=0;j<34;j++) rte_pktmbuf_free(retained[t][j].data);
    retained_ready=0;
  }''')
    p.write_text(s)

