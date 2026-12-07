# SPDX-License-Identifier: LicenseRef-CSSL-1.0

from pathlib import Path
def apply(c):
    p=c/'rx_team.inc';s=p.read_text().replace('launched, dedicated;', 'launched, dedicated, vector_idle;')
    old='    while(atomic_load_explicit(address,memory_order_acquire)==old) _mm_pause();'
    assert s.count(old)==1
    s=s.replace(old,'''    if(vector_idle){
      // Register-only activity while polling. This consumes power between slots.
      // No application data is accessed or computed before the arrival timestamp.
      __m512h v=_mm512_set1_ph(0.25), half=_mm512_set1_ph(0.5);
      while(atomic_load_explicit(address,memory_order_acquire)==old){
        __asm__ volatile("vfmadd132ph %1,%1,%0" : "+v"(v) : "v"(half));
        _mm_pause();
      }
    } else while(atomic_load_explicit(address,memory_order_acquire)==old) _mm_pause();''')
    s=s.replace('  dedicated=getenv("R261_POLL")!=NULL;', '  dedicated=getenv("R261_POLL")!=NULL; vector_idle=getenv("R261_VECTOR_IDLE")!=NULL;')
    p.write_text(s)
    p=c/'fp16_fft.c';s=p.read_text()
    anchor='void fp16_front('
    assert s.count(anchor)==1
    i=s.index(anchor)
    s=s[:i]+'''struct owner_job {struct antenna_job *antennas; int lane;};
static void owned_symbols(void *arg){
  const struct owner_job *owner=arg;
  bool selected[NSYM]={0};
  for(int s=0;s<NSYM;s++){
    // The 12 scheduled symbols are distributed in the same 3-symbol spans as demapping.
    int core=s<12?s/3:(s-12);
    selected[s]=owner->antennas[0].used[s] && core==owner->lane;
  }
  for(int a=0;a<NANT;a++){
    struct antenna_job local=owner->antennas[a]; local.used=selected;
    antenna_fft(&local);
  }
}
'''+s[i:]
    s=s.replace('  if(rx_four()) rx_parallel(antenna_fft,jobs,sizeof(jobs[0]));','''  if(getenv("R261_OWN_SYMBOL")){
    struct owner_job owners[4];
    for(int i=0;i<4;i++) owners[i]=(struct owner_job){jobs,i};
    rx_parallel(owned_symbols,owners,sizeof(owners[0]));
  } else if(rx_four()) rx_parallel(antenna_fft,jobs,sizeof(jobs[0]));''')
    p.write_text(s)

