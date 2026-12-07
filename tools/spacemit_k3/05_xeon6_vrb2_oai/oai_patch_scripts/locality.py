# SPDX-License-Identifier: LicenseRef-CSSL-1.0

"""Retain coefficient tables, compute diagnostic energy where the antenna is hot."""
def apply(c):
    def only(s,a,b):
        if s.count(a)!=1: raise ValueError(a)
        return s.replace(a,b)
    p=c/'radio_fp16.h';p.write_text(p.read_text()+'\nextern uint32_t rx_symbol_energy[NANT][NSYM];\n')
    p=c/'fp16_fft.c';s=p.read_text()
    s=only(s,'struct antenna_job {','#include "PHY/TOOLS/tools_defs.h"\nuint32_t rx_symbol_energy[NANT][NSYM];\nstatic int locality;\nstruct antenna_job {')
    anchor='    }\n  }\n}\nvoid fp16_front'
    s=only(s,anchor,'''    }
    if(locality) rx_symbol_energy[job->antenna][s]=signal_energy_nodc(job->out+s*FFT_N,ACTIVE);
  }
}
void fp16_front''')
    s=only(s,'  int begins[NSYM]={0};','''  locality=getenv("R261_LOCAL")!=NULL;
  int begins[NSYM]={0};
  static int valid;
  static c16_t last_symbols[NSYM],last_shifts[ACTIVE];
  const c16_t *rotations=fp->symbol_rotation[link]+(slot%fp->slots_per_subframe)*NSYM;
  int refresh=!locality || !valid || memcmp(last_symbols,rotations,sizeof(last_symbols)) ||
              memcmp(last_shifts,fp->timeshift_symbol_rotation,sizeof(last_shifts));''')
    s=only(s,'  _Alignas(64) rx_half phases[NSYM][PAD];','  static _Alignas(64) rx_half phases[NSYM][PAD];')
    s=only(s,'    for(int k=0;k<ACTIVE;k+=16){\n      int left','    if(refresh) for(int k=0;k<ACTIVE;k+=16){\n      int left')
    s=only(s,'  struct antenna_job jobs[NANT];','''  if(locality && refresh){
    for(int s=0;s<NSYM;s++) AssertFatal(used[s],"cached plan assumes all symbols present");
    memcpy(last_symbols,rotations,sizeof(last_symbols));
    memcpy(last_shifts,fp->timeshift_symbol_rotation,sizeof(last_shifts));
    valid=1;
  }
  struct antenna_job jobs[NANT];''')
    p.write_text(s)
    p=c/'nr_ulsch_demodulation.c';s=p.read_text()
    a='symb_energy += signal_energy_nodc(ul_ch, rel15_ul_ref->rb_size * NR_NB_SC_PER_RB);'
    s=only(s,a,'''if(getenv("R261_LOCAL")){
        AssertFatal(start_sc==0 && aarx<4 && rel15_ul_ref->rb_size==273,"power window geometry");
        symb_energy+=rx_symbol_energy[aarx][symbol];
      } else '''+a)
    p.write_text(s)

