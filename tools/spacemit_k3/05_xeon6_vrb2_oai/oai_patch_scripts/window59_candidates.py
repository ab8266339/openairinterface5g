# SPDX-License-Identifier: LicenseRef-CSSL-1.0

"""Build private, bit-audited experiments without touching the qualified AAL plugin."""
import shutil
def build_paths(src,out,pkg,stock,warm,grid,obj,cc,app,one):
    # The unchanged cold reference is the qualified two-batch write-elision binary.
    modes=(pkg/'arms').read_text().strip().split(',')
    source_dem=(src/'nr_ulsch_demodulation.c').read_text()
    source_soft=(src/'fp16_symbols.inc').read_text()
    source_tile=(src/'tile.inc').read_text()
    source_early=(src/'early_dem.inc').read_text()
    mask_start='''static _Alignas(64) __mmask32 sign_masks[12][(ACTIVE+3)/4];
static void refresh_masks(const int16_t *seq,int n){
  int offset=0;
  for(int s=0;s<12;s++){
    const int nbits=(s?ACTIVE:ACTIVE/2)*8;
    for(int k=0;k<nbits;k+=32){
      const int count=min(32,nbits-k);__mmask32 valid=count==32?~(__mmask32)0:(1u<<count)-1;
      __m512i v=_mm512_maskz_loadu_epi16(valid,seq+offset+k);
      __mmask32 neg=_mm512_cmpeq_epi16_mask(v,_mm512_set1_epi16(-1));
      AssertFatal(((neg|_mm512_cmpeq_epi16_mask(v,_mm512_set1_epi16(1)))&valid)==valid,"non-binary descrambling sign");
      sign_masks[s][k/32]=neg;
    }
    offset+=nbits;
  }
  AssertFatal(offset==n,"unexpected descrambling length");
}
'''
    plane='''__m512i a01=_mm512_shuffle_i32x4(v0,v1,0x44),a23=_mm512_shuffle_i32x4(v2,v3,0x44);
    __m512i b01=_mm512_shuffle_i32x4(v0,v1,0xee),b23=_mm512_shuffle_i32x4(v2,v3,0xee);
    __m512i out[4]={_mm512_shuffle_i32x4(a01,a23,0x88),_mm512_shuffle_i32x4(a01,a23,0xdd),
                    _mm512_shuffle_i32x4(b01,b23,0x88),_mm512_shuffle_i32x4(b01,b23,0xdd)};
'''
    begin=source_tile.index('  if(first==dmrs)')
    end=source_tile.index('  __atomic_add_fetch',begin)
    grouped='''  const int start=first;
  if(first==dmrs){
    demap_fp16(v,p,first,shift,v->ulsch_llrs+map->ulsch_offset[first],r->scrambling_sequences[0]+v->llr_offset[first]);
    first++;
  }
  const bool three=(stop-first==3);
  for(int j=0;j<ACTIVE;j+=16){
    __m512h z0=_mm512_setzero_ph(),z1=z0,z2=z0,norm=z0;
    for(int a=0;a<4;a++){
      __m512h h=load_half(rx_channel[a][dmrs]+j);
      z0=_mm512_fcmadd_pch(load_half(rx_grid[a][first]+j),h,z0);
      z1=_mm512_fcmadd_pch(load_half(rx_grid[a][first+1]+j),h,z1);
      if(three)z2=_mm512_fcmadd_pch(load_half(rx_grid[a][first+2]+j),h,z2);
      norm=_mm512_fcmadd_pch(h,h,norm);
    }
    __m512i real=_mm512_and_si512((__m512i)norm,_mm512_set1_epi32(65535));
    __m512h e=(__m512h)_mm512_or_si512(real,_mm512_slli_epi32(real,16));
    emit_soft(v,first,ACTIVE,j,scale,z0,e,v->ulsch_llrs+map->ulsch_offset[first],r->scrambling_sequences[0]+v->llr_offset[first]);
    emit_soft(v,first+1,ACTIVE,j,scale,z1,e,v->ulsch_llrs+map->ulsch_offset[first+1],r->scrambling_sequences[0]+v->llr_offset[first+1]);
    if(three)emit_soft(v,first+2,ACTIVE,j,scale,z2,e,v->ulsch_llrs+map->ulsch_offset[first+2],r->scrambling_sequences[0]+v->llr_offset[first+2]);
  }
'''
    for kind in sorted(set(a.removeprefix('cold') for a in modes)-{'base'}):
        tag=kind.removeprefix('warmgrid') or 'grid'
        efficient=tag in ('compact','fused','stack','tuned','lean')
        inline_energy=tag in ('fused','stack','tuned','lean')
        soft=source_soft;early=source_early;tile=source_tile;dem=source_dem
        if efficient:
            assert soft.count('#define GROUP(n)')==2
            import re
            soft=re.sub(r'#define GROUP\(n\).*?#undef GROUP',lambda m:plane,soft,flags=re.S)
            signs='''__m512i signs=_mm512_maskz_loadu_epi16(valid,seq+pos);
      _mm512_mask_storeu_epi16(llr+pos,valid,_mm512_mullo_epi16(out[g],signs));'''
            assert soft.count(signs)==2
            soft=mask_start+soft.replace(signs,'''__m512i word=out[g];
      word=_mm512_mask_sub_epi16(word,sign_masks[symbol][pos/32],_mm512_setzero_si512(),word);
      _mm512_mask_storeu_epi16(llr+pos,valid,word);''')
            early=one(early,'    cached_len=n;','    refresh_masks(early_signs,n);\n    cached_len=n;')
            # The private path is already limited to no scope, no UCI, no PTRS.
            mirror='    _mm512_mask_storeu_epi32(pv->rxdataF_comp[0]+symbol*((ACTIVE+15)&~15)+j,mask,q0);'
            assert soft.count(mirror)==2
            soft=soft.replace(mirror,'    (void)mask;')
        if inline_energy:
            tile=source_tile[:begin]+grouped+source_tile[end:]
            # The only remaining scalar-symbol call is DMRS in this specialization.
            a='    __m512h z=_mm512_setzero_ph();'
            soft=one(soft,a,'    __m512h norm=_mm512_setzero_ph();\n'+a)
            soft=one(soft,'      z=_mm512_fcmadd_pch(y,h,z);','      z=_mm512_fcmadd_pch(y,h,z);norm=_mm512_fcmadd_pch(h,h,norm);')
            a='    __m512h e=stride==1?load_half(energy):(__m512h)_mm512_i32gather_epi32(odd,energy,4);'
            soft=one(soft,a,'''    __m512i re=_mm512_and_si512((__m512i)norm,_mm512_set1_epi32(65535));
    __m512h e=(__m512h)_mm512_or_si512(re,_mm512_slli_epi32(re,16));''')
            marker='  if(full_rx() && early_mode<2 && !band_tile)cache_energy(__builtin_ctz(rel15_ul_ref->ul_dmrs_symb_pos));'
            dem=one(dem,marker,'  AssertFatal(full_rx() && early_mode==1 && !band_tile && !gNB->scopeData,"unexpected fused grant");')
        # Keep variant switches out of data loops; check all received LLRs against
        # original golden payloads in dedicated audit launches.
        for n,s in [('nr_ulsch_demodulation.c',dem),('fp16_symbols.inc',soft),('early_dem.inc',early),('tile.inc',tile)]:
            (src/n).write_text(s)
        demobj=out/('dem_'+kind+'.o')
        if efficient:cc(src,'nr_ulsch_demodulation.c','nr_ulsch_demodulation.c',demobj)
        for arm in modes:
            if arm.removeprefix('cold')!=kind:continue
            cold=arm.startswith('cold')
            grid_on=cold or arm.startswith('warmgrid')
            fft=grid/'fp16_fft.c.o' if (grid/'fp16_fft.c.o').exists() and grid_on else stock/'fp16_fft.o'
            if grid_on:assert fft.parent==grid
            dem0=demobj if efficient else (obj if cold else warm)/'nr_ulsch_demodulation.c.o'
            app(out/arm,fft,dem0)
    # Main binary is used for the maintenance admission checks, not measurements.
    shutil.copy2(warm/'nr_ulsim',out/'nr_ulsim');shutil.copy2(stock/'libldpc_aal.so',out/'libldpc_aal.so')

    for arm in modes:
        srcapp=(grid/'grid' if arm=='coldbase' else warm) if arm in ('base','coldbase') else out/arm
        aud=out/('audit_'+arm);aud.mkdir()
        shutil.copy2(srcapp/'nr_ulsim',aud/'nr_ulsim')
        shutil.copy2(grid/'audit_grid'/'libldpc_aal.so',aud/'libldpc_aal.so')
