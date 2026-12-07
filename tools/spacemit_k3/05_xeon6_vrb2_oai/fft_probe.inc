/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

static uint32_t *fft_in[28],*fft_out[28];
static int (*submit_fft)(void);
void rx_fft_register(uint32_t *in[],uint32_t *out[],int(*submit)(void)){
  memcpy(fft_in,in,sizeof(fft_in)); memcpy(fft_out,out,sizeof(fft_out)); submit_fft=submit;
}
static rx_half probe_grid[NANT][NSYM][PAD];
static c16_t probe_mirror[NANT][NSYM][PAD];
static rx_half split_tw[4][PAD];
static int fft_trials;
struct probe_latency {uint64_t pack,queue,combine;};
static struct probe_latency fft_times[256];
static double probe_cpu_power,device_power,real_dot,imag_dot,error_power;
static uint64_t ns_now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
struct fft_probe_job {int antenna; struct antenna_job *source;};
static void pack_fft(void *arg){
  struct fft_probe_job *job=arg; int a=job->antenna;
  const int *begin=job->source[a].begins;
  const __m512i stride=_mm512_setr_epi32(0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60);
  for(int s=0;s<14;s++)for(int r=0;r<4;r++){
    int lane=4*a+r;
    uint32_t *dst=fft_in[s*2+lane/8]+(lane%8)*1024;
    const c16_t *src=job->source[a].in+begin[s]+r;
    for(int j=0;j<1024;j+=16)_mm512_storeu_si512(dst+j,_mm512_i32gather_epi32(stride,src+4*j,4));
  }
}
static void combine_fft(void *arg){
  struct fft_probe_job *job=arg; int a=job->antenna;
  for(int s=0;s<14;s++)for(int k=0;k<ACTIVE;k+=16){
    int bin=(k+FFT_N-ACTIVE/2)&(FFT_N-1), off=bin&1023;
    __m512h acc=_mm512_setzero_ph();
    for(int r=0;r<4;r++){
      int lane=4*a+r;
      c16_t *src=(c16_t*)fft_out[s*2+lane/8]+(lane%8)*1024;
      __m512h z;
      if(off<=1008) z=c16_scaled(src+off,1.f/256);
      else{
        c16_t tmp[16];for(int j=0;j<16;j++)tmp[j]=src[(off+j)&1023];
        z=c16_scaled(tmp,1.f/256);
      }
      acc=_mm512_fmadd_pch(z,load_half(split_tw[r]+k),acc);
    }
    acc=_mm512_fmul_pch(acc,load_half(job->source[a].phases[s]+k));
    store_half(probe_grid[a][s]+k,acc);
    _mm512_storeu_si512(probe_mirror[a][s]+k,to_fixed(_mm512_mul_ph(acc,_mm512_set1_ph(128))));
  }
}
static void run_fft_probe(struct antenna_job *sources){
  if(!submit_fft || fft_trials>=200) return;
  if(!fft_trials){
    for(int r=0;r<4;r++)for(int k=0;k<PAD;k++){
      int bin=(k+FFT_N-ACTIVE/2)&(FFT_N-1);
      double angle=-2*M_PI*r*bin/FFT_N;
      split_tw[r][k]=(rx_half){cos(angle),sin(angle)};
    }
  }
  struct fft_probe_job jobs[4];for(int i=0;i<4;i++) jobs[i]=(struct fft_probe_job){i,sources};
  uint64_t t0=ns_now();rx_parallel(pack_fft,jobs,sizeof(jobs[0]));
  uint64_t t1=ns_now();
  AssertFatal(submit_fft()==0,"VRB2 FFT operation failed");
  uint64_t t2=ns_now();rx_parallel(combine_fft,jobs,sizeof(jobs[0]));
  uint64_t t3=ns_now();
  fft_times[fft_trials]=(struct probe_latency){t1-t0,t2-t1,t3-t2};
  // Check all active bins on every symbol and antenna on first and last slots.
  if(fft_trials==0 || fft_trials==199){
    for(int a=0;a<4;a++)for(int s=0;s<14;s++)for(int k=0;k<ACTIVE;k++){
      rx_half x=rx_grid[a][s][k],y=probe_grid[a][s][k];
      double xr=x.r,xi=x.i,yr=y.r,yi=y.i;
      probe_cpu_power+=xr*xr+xi*xi; device_power+=yr*yr+yi*yi;
      real_dot+=xr*yr+xi*yi;imag_dot+=xi*yr-xr*yi;
      error_power+=(xr-yr)*(xr-yr)+(xi-yi)*(xi-yi);
    }
  }
  fft_trials++;
}
__attribute__((destructor)) static void flush_probe(void){
  if(!fft_trials)return;
  FILE *f=fopen("fft_probe.csv","w"); if(!f)return;
  fprintf(f,"request,pack_ns,queue_ns,combine_ns\n");
  for(int i=0;i<fft_trials;i++)fprintf(f,"%d,%llu,%llu,%llu\n",i,(unsigned long long)fft_times[i].pack,(unsigned long long)fft_times[i].queue,(unsigned long long)fft_times[i].combine);
  fclose(f);
  printf("FFT_PROBE trials=%d signal=%.15g device=%.15g dot_re=%.15g dot_im=%.15g error=%.15g mirror_sample=%d\n",fft_trials,probe_cpu_power,device_power,real_dot,imag_dot,error_power,probe_mirror[3][13][ACTIVE-1].r);
}

