# SPDX-License-Identifier: LicenseRef-CSSL-1.0

def apply(c):
    p=c/'batch.inc';s=p.read_text()
    a='const int width=pipeline_width, n=(NSYM+width-1)/width;'
    assert s.count(a)==1
    s=s.replace(a,'const int width=pipeline_width;\n  const int split=getenv("RX_TWO_SPLIT")!=NULL;\n  const int n=split?2:(NSYM+width-1)/width;')
    s=s.replace('  if(pipeline_mode==4)', '  if(split){e[1].lo=width;e[1].hi=NSYM;}\n  if(pipeline_mode==4)')
    p.write_text(s)
    p=c/'radio_fp16.h';p.write_text(p.read_text()+'\nextern int32_t batch_channel_level[4];\n')
    p=c/'fp16_chest.inc';s=p.read_text()
    a='  *residual+=_mm512_reduce_add_epi64(sum);'
    assert s.count(a)==1
    s=s.replace(a,'''  if(getenv("RX_LEVEL")){
    const int first=job->pusch_pdu->start_symbol_index;
    const int comb=first==s, n=comb?ACTIVE/2:ACTIVE, padded=(n+15)&~15;
    _Alignas(64) c16_t samples[PAD];
    if(comb){for(int i=0;i<n;i++)samples[i]=mirror[2*i+1];}
    else memcpy(samples,mirror,n*sizeof(c16_t));
    memset(samples+n,0,(padded-n)*sizeof(c16_t));
    batch_channel_level[antenna]=signal_energy_nodc(samples,padded);
  }
'''+a)
    p.write_text(s)
    p=c/'nr_ulsch_demodulation.c';s=p.read_text()
    start=s.index('  // extract the first dmrs for the channel level computation')
    end=s.index('  if (total_layers == 2', start)
    old=s[start:end].replace('  int avgs = 0;','  avgs=0;')
    s=s[:start]+'''  int avgs=0;
  if(!getenv("RX_LEVEL") || getenv("RX_NOISE_CHECK")){
'''+old+'''    if(getenv("RX_LEVEL")){
      for(int a=0;a<4;a++) AssertFatal(avg[0][a]==batch_channel_level[a],"channel level differs");
      checked_levels+=4;
    }
  }else{
    AssertFatal(group_size==1 && total_layers==1 && num_sp_streams==4 && !ptrs_info.n_ptrs && meas_symbol==rel15_ul_ref->start_symbol_index && !gNB->chest_time,"unsupported cached channel level");
    for(int a=0;a<4;a++) avgs=cmax(avgs,batch_channel_level[a]);
  }
'''+s[end:]
    s=s.replace('#include "fp16_symbols.inc"','#include "fp16_symbols.inc"\nint32_t batch_channel_level[4];\nstatic unsigned checked_levels;\n__attribute__((destructor)) static void print_levels(void){fprintf(stderr,"BATCH_LEVEL_CHECK %u\\n",checked_levels);}')
    p.write_text(s)

