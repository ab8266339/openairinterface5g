# SPDX-License-Identifier: LicenseRef-CSSL-1.0

def apply(src,c):
    p=c/'radio_fp16.h'
    p.write_text(p.read_text()+'''
extern uint32_t batch_noise[4][2][273];
extern const c16_t *batch_noise_grid[4][2];
''')
    p=c/'fft_probe.inc';s=p.read_text()
    marker='static void combine_dispatch(void *arg){'
    new='''uint32_t batch_noise[4][2][273];
const c16_t *batch_noise_grid[4][2];
static inline uint32_t energy12(const c16_t *p){
  __m128 lo=_mm_cvtepi32_ps(_mm_madd_epi16(_mm_loadu_si128((const __m128i*)p),_mm_loadu_si128((const __m128i*)p)));
  __m128i b=_mm_loadu_si128((const __m128i*)(p+4)),c=_mm_loadu_si128((const __m128i*)(p+8));
  __m128 sum=_mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(_mm_madd_epi16(b,b)),lo),_mm_cvtepi32_ps(_mm_madd_epi16(c,c)));
  sum=_mm_add_ps(sum,_mm_movehl_ps(sum,sum));sum=_mm_add_ss(sum,_mm_shuffle_ps(sum,sum,1));
  return roundf(_mm_cvtss_f32(sum)/12.f);
}
'''+marker
    assert s.count(marker)==1;s=s.replace(marker,new)
    a='  if(hw_live)for(int s=job->lo;s<job->hi;s++)rx_symbol_energy'
    assert s.count(a)==1
    s=s.replace(a,'''  if(hw_live && getenv("RX_NOISE")){
    int antenna=job->antenna;
    for(int s=job->lo;s<job->hi;s++)if(s>=12){
      c16_t *grid=job->source[antenna].out+s*FFT_N;
      for(int rb=0;rb<273;rb++)batch_noise[antenna][s-12][rb]=energy12(grid+12*rb);
      batch_noise_grid[antenna][s-12]=grid;
    }
  }
'''+a)
    p.write_text(s)
    f=src/'openair1/PHY/NR_ESTIMATION/nr_measurements_gNB.c'
    s=f.read_text().replace('#define I0_SKIP_DC 1','#include "radio_fp16.h"\n#define I0_SKIP_DC 1\nstatic unsigned cached, checked;\n__attribute__((destructor)) static void report_noise(void){fprintf(stderr,"BATCH_NOISE reused=%u verified=%u\\n",cached,checked);}')
    a='  int nb_symb[MAX_BWP_SIZE] = {0};'
    assert s.count(a)==1
    s=s.replace(a,a+'\n  const bool use=getenv("RX_NOISE")!=NULL, verify=getenv("RX_NOISE_CHECK")!=NULL;')
    a='          int32_t signal_energy = signal_energy_nodc(ul_ch, 12);'
    assert s.count(a)==1
    s=s.replace(a,'''          int32_t signal_energy;
          if(use && aarx<4 && s>=12 && s<14 && rb<273 && batch_noise_grid[aarx][s-12]==ul_ch-12*rb){
            signal_energy=batch_noise[aarx][s-12][rb]; cached++;
            if(verify){AssertFatal(signal_energy==(int32_t)signal_energy_nodc(ul_ch,12),"noise statistic changed");checked++;}
          }else signal_energy=signal_energy_nodc(ul_ch,12);''')
    (c/f.name).write_text(s)

