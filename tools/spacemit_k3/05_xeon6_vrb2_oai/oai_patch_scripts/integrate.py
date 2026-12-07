# SPDX-License-Identifier: LicenseRef-CSSL-1.0

from pathlib import Path
import shutil

def apply(src, pkg, candidate):
    def replace(s,a,b):
        if s.count(a)!=1: raise ValueError(a)
        return s.replace(a,b)
    for name in ('radio_fp16.h','fp16_fft.c','fp16_chest.inc','fp16_symbols.inc'):
        shutil.copyfile(pkg/name,candidate/name)
    sim=candidate/'ulsim.c'
    s=sim.read_text()
    s=replace(s,'#include "time_meas.h"','#include "time_meas.h"\n#include "radio_fp16.h"')
    s=replace(s,'        nr_ofdm_demod_and_rx_rotation(rxdata,','        (full_rx() ? fp16_front : nr_ofdm_demod_and_rx_rotation)(rxdata,')
    # Counters exported by the linked FP16 implementation prove per-arm dispatch.
    s=replace(s,'  fprintf(stderr,"R261_IQ_BYTES=', '  fprintf(stderr,"FP16_DISPATCH fft=%u chest=%u symbol=%u\\n",rx_fft_count,rx_est_count,rx_sym_count);\n  fprintf(stderr,"R261_IQ_BYTES=')
    s=replace(s,'static FILE *r261_iq_file;', 'extern unsigned rx_fft_count,rx_est_count,rx_sym_count;\nstatic FILE *r261_iq_file;')
    s=replace(s,'        unsigned r261_cpu_start=', '        if (r261_service_count==0) fprintf(stderr,"RADIO_CONFIG ul_hz=%llu dl_hz=%llu mu=%d fft=%d\\n",(unsigned long long)gNB->frame_parms.ul_CarrierFreq,(unsigned long long)gNB->frame_parms.dl_CarrierFreq,gNB->frame_parms.numerology_index,gNB->frame_parms.ofdm_symbol_size);\n        unsigned r261_cpu_start=')
    sim.write_text(s)
    est=src/'openair1/PHY/NR_ESTIMATION/nr_ul_channel_estimation.c'
    s=replace(est.read_text(),'static void nr_pusch_antenna_processing(void *arg)', '#include "radio_fp16.h"\n#include "fp16_chest.inc"\nstatic void nr_pusch_antenna_processing(void *arg)')
    a='    if (pusch_pdu->dmrs_config_type == pusch_dmrs_type1 && chest_freq == 0) {'
    s=replace(s,a,'''    if (full_rx()) {
      AssertFatal(pusch_pdu->dmrs_config_type==pusch_dmrs_type1 && chest_freq==0 && delta==0 && k0==0 && aa_start==0 && nl==0 && nb_rb_pusch==273 && num_sp_streams==4 && !rdata->scope, "unsupported experimental CE profile\\n");
      estimate_fp16(rdata,antenna,pilot,max_ch,&noise_amp2,&nest_count);
    } else '''+a.strip())
    (candidate/est.name).write_text(s)
    demod=src/'openair1/PHY/NR_TRANSPORT/nr_ulsch_demodulation.c'
    s=replace(demod.read_text(),'static void inner_rx(', '#include "radio_fp16.h"\n#include "fp16_symbols.inc"\nstatic void inner_rx(')
    anchor='  if (dmrs_symb_idx > 0)'
    s=replace(s,anchor, '  if (full_rx()) cache_energy(__builtin_ctz(rel15_ul_ref->ul_dmrs_symb_pos));\n'+anchor)
    anchor='    int soffset = (slot % RU_RX_SLOT_DEPTH)'
    s=replace(s,anchor,'''    if (full_rx()) {
      const nr_uci_mapping_t *map = &rdata->map_uci[0];
      AssertFatal(!map->d_ack[symbol] && !map->d_csi1[symbol] && !map->d_csi2[symbol] && rdata->group_size==1 && !rdata->ptrs_symb_pos && rel15_ul->nrOfLayers==1 && rel15_ul->qam_mod_order==8 && rel15_ul->num_dmrs_cdm_grps_no_data==1 && __builtin_popcount(rel15_ul->ul_dmrs_symb_pos)==1, "unsupported fused layout");
      demap_fp16(pusch_vars,rel15_ul,symbol,pusch_vars->log2_maxh+rdata->layers_attenuation,
        pusch_vars->ulsch_llrs+map->ulsch_offset[symbol],rdata->scrambling_sequences[0]+pusch_vars->llr_offset[symbol]);
      continue;
    }
''' +anchor)
    (candidate/demod.name).write_text(s)
