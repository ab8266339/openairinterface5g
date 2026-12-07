# SPDX-License-Identifier: LicenseRef-CSSL-1.0

def apply(c):
    p=c/'fp16_fft.c'; s=p.read_text(); anchor='  if(getenv("R261_OWN_SYMBOL")){'
    assert s.count(anchor)==1
    s=s.replace(anchor,'''  if(getenv("R261_HW_LIVE")){
    AssertFatal(submit_fft,"no FFT queue available");
    run_fft_probe(jobs);
  } else '''+anchor.strip())
    s=s.replace('if(getenv("R261_HW_PROBE"))run_fft_probe(jobs);','if(getenv("R261_HW_PROBE") && !getenv("R261_HW_LIVE"))run_fft_probe(jobs);')
    p.write_text(s)
    p=c/'fft_probe.inc'; s=p.read_text()
    s=s.replace('static int fft_trials;', 'static int fft_trials,hw_live;')
    s=s.replace('store_half(probe_grid[a][s]+k,acc);\n    _mm512_storeu_si512(probe_mirror[a][s]+k,to_fixed(_mm512_mul_ph(acc,_mm512_set1_ph(128))));','''rx_half *hg=hw_live?rx_grid[a][s]:probe_grid[a][s];
    c16_t *mirror=hw_live?job->source[a].out+s*FFT_N:probe_mirror[a][s];
    store_half(hg+k,acc);
    _mm512_storeu_si512(mirror+k,to_fixed(_mm512_mul_ph(acc,_mm512_set1_ph(128))));''')
    i=s.index('static void run_fft_probe(')
    s=s[:i]+'''static void radix4_combine(void *arg){
  struct fft_probe_job *job=arg; int a=job->antenna;
  _Alignas(64) rx_half spectrum[FFT_N];
  for(int s=0;s<NSYM;s++){
    const c16_t *src[4];
    for(int r=0;r<4;r++){
      int lane=4*a+r;
      src[r]=(c16_t*)fft_out[2*s+lane/8]+1024*(lane%8);
    }
    for(int k=0;k<1024;k+=16){
      __m512h q0=c16_scaled(src[0]+k,1.f/256);
      __m512h q1=_mm512_fmul_pch(c16_scaled(src[1]+k,1.f/256),load_half(split_tw[1]+ACTIVE/2+k));
      __m512h q2=_mm512_fmul_pch(c16_scaled(src[2]+k,1.f/256),load_half(split_tw[2]+ACTIVE/2+k));
      __m512h q3=_mm512_fmul_pch(c16_scaled(src[3]+k,1.f/256),load_half(split_tw[3]+ACTIVE/2+k));
      __m512h e=_mm512_add_ph(q0,q2), o=_mm512_add_ph(q1,q3);
      __m512h f=_mm512_sub_ph(q0,q2), g=_mm512_sub_ph(q1,q3);
      __m512h rot=(__m512h)_mm512_xor_si512(_mm512_rol_epi32((__m512i)g,16),_mm512_set1_epi32((int)0x80000000u));
      store_half(spectrum+k,_mm512_add_ph(e,o)); store_half(spectrum+k+1024,_mm512_add_ph(f,rot));
      store_half(spectrum+k+2048,_mm512_sub_ph(e,o)); store_half(spectrum+k+3072,_mm512_sub_ph(f,rot));
    }
    for(int k=0;k<ACTIVE;k+=16){
      int bin=(FFT_N-ACTIVE/2+k)&(FFT_N-1);
      __m512h z;
      if(bin<=FFT_N-16)z=load_half(spectrum+bin);
      else {rx_half tmp[16];for(int j=0;j<16;j++)tmp[j]=spectrum[(bin+j)&(FFT_N-1)];z=load_half(tmp);}
      z=_mm512_fmul_pch(z,load_half(job->source[a].phases[s]+k));
      store_half(rx_grid[a][s]+k,z);
      _mm512_storeu_si512(job->source[a].out+s*FFT_N+k,to_fixed(_mm512_mul_ph(z,_mm512_set1_ph(128))));
    }
  }
}
static void combine_dispatch(void *arg){
  struct fft_probe_job *job=arg;
  if(getenv("R261_RADIX_COMBINE"))radix4_combine(arg);else combine_fft(arg);
  if(hw_live)for(int s=0;s<NSYM;s++)rx_symbol_energy[job->antenna][s]=signal_energy_nodc(job->source[job->antenna].out+s*FFT_N,ACTIVE);
}
'''+s[i:]
    s=s.replace('  if(!submit_fft || fft_trials>=200) return;', '  hw_live=getenv("R261_HW_LIVE")!=NULL;\n  AssertFatal(submit_fft && fft_trials<200,"FFT count exceeded");')
    s=s.replace('rx_parallel(combine_fft,jobs','rx_parallel(combine_dispatch,jobs')
    s=s.replace('if(fft_trials==0 || fft_trials==199){','if(!hw_live && (fft_trials==0 || fft_trials==199)){')
    s=s.replace('  if(!fft_trials)return;','  if(!fft_trials)return;\n  printf("FFT_LIVE use=%d count=%d\\n",hw_live,fft_trials);')
    p.write_text(s)

