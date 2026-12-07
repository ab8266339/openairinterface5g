# SPDX-License-Identifier: LicenseRef-CSSL-1.0

import shutil

def apply(pkg,c):
    def one(s,a,b):
        if s.count(a)!=1: raise ValueError(a)
        return s.replace(a,b)
    p=c/'nr_measurements_gNB.c'
    s=p.read_text()
    shutil.copyfile(pkg/'noise_reduce.inc',c/'noise_reduce.inc')
    a='void gNB_I0_measurements('
    s=one(s,a,'#include "noise_reduce.inc"\nstatic unsigned fast_noise_slots,noise_checks;\n'+a)
    a='  for (int s = first_symb;'
    # This is the unique loop in gNB_I0_measurements.
    i=s.index(a,s.index('void gNB_I0_measurements('))
    j=s.index('  int nb_rb=0;',i)
    s=s[:i]+'''  int mask_count[MAX_BWP_SIZE]={0};
  unsigned reduced[4][273]={{0}}, hits=0;
  bool reduced_ok=getenv("RX_NOISE_REDUCE") && use && reduce_noise_bands(frame_parms,common_vars,slot,first_symb,num_symb,rb_mask_ul,mask_count,reduced,&hits);
  if(reduced_ok)fast_noise_slots++;
  if(!reduced_ok || verify){
'''+s[i:j]+'''    if(reduced_ok){
      AssertFatal(!memcmp(mask_count,nb_symb,sizeof(nb_symb)) && !memcmp(reduced,tmp_n0_subband,sizeof(reduced)),"noise reduction mismatch");noise_checks++;
    }
  } else {
    memcpy(nb_symb,mask_count,sizeof(nb_symb));memcpy(tmp_n0_subband,reduced,sizeof(reduced));cached+=hits;
  }
'''+s[j:]
    s+='''\n__attribute__((destructor)) static void report_reduced(void){fprintf(stderr,"NOISE_REDUCE slots=%u checked=%u\\\\n",fast_noise_slots,noise_checks);}\n'''.replace('\\\\n','\\n')
    p.write_text(s)
    p=c/'nrLDPC_coding_aal.c';s=p.read_text()
    # Process environment is immutable after init; keep the legacy variant selectable.
    a='  unsigned int lcore_id, used_cores = 0;'
    i=s.index(a,s.index('int start_pmd_dec('))
    s=s[:i]+'''  if(getenv("RX_LIGHT_HOST") && op_params->num_lcores==1){
    struct thread_params tp={.dev_id=ad->dev_id,.lcore_id=rte_lcore_id(),.op_params=op_params,.data_buffers=data_buffers,.bbdev_op_pool=ad->bbdev_dec_op_pool,.queue_id=ad->dec_queue,.nrLDPC_slot_decoding_parameters=nrLDPC_slot_decoding_parameters};
    rte_atomic16_set(&op_params->sync,SYNC_START);
    return pmd_lcore_ldpc_dec(&tp);
  }
'''+s[i:]
    a='uint8_t l_ol[num_segments * LDPC_MAX_CB_SIZE]'
    s=one(s,a,'uint8_t l_ol[(getenv("RX_LIGHT_HOST") && getenv("R261_DIRECT"))?1:num_segments * LDPC_MAX_CB_SIZE]')
    p.write_text(s)
    p=c/'nr_ulsch_demodulation.c';s=p.read_text()
    a='scrambling_sequences[group_size][max_G + 96]'
    s=one(s,a,'scrambling_sequences[group_size][(getenv("RX_LIGHT_HOST") && getenv("R261_DIRECT"))?1:max_G+96]');p.write_text(s)


    from delay_patch import apply as apply_delay
    apply_delay(c)
