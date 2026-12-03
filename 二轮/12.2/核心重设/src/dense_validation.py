"""Freeze prescription; validate all 30 inputs on denser, independent wavelengths."""
import csv,json
import numpy as np
from core import *
def main():
    extra=json.loads((R/'independent_inputs.json').read_text())
    for key,terms in extra.items():
        INPUTS[key]=[(complex(*c),d,w,f,g) for c,d,w,f,g in terms];REF[key]=reference(key)
    d=json.loads((R/'prescriptions.json').read_text())['positive6'];rows=[];outputs=[]
    waves=np.unique(np.r_[np.linspace(380,780,129),np.linspace(488,633,65)])
    for i,nm in enumerate(waves):
        A,B,_,_=matrix(d,nm)
        for key in INPUTS:
            p,diag=wave(d,nm,key);outputs.append(p)
            rows.append(dict(nm=nm,input=key,ABCD=err(reference(key,nm*1e-9*B[0],A[0]),REF[key]),ASM=err(p,REF[key]),**diag))
        if i%20==0:print('validated',i+1,'of',len(waves),flush=True)
    with (R/'dense_scores.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    np.savez_compressed(R/'dense_outputs.npz',pixel_powers=np.array(outputs),reference=np.array(list(REF.values())),names=np.array(list(INPUTS)),wavelengths=waves,edges=ED)
    checks=[]
    for band,(lo,hi) in [('narrow',(488,633)),('visible',(380,780))]:
        rr=[r for r in rows if lo<=r['nm']<=hi];worst=max(rr,key=lambda r:r['ASM']);nm=worst['nm'];key=worst['input']
        p,_=wave(d,nm,key);fine,_=wave(d,nm,key,N=65536);wide,_=wave(d,nm,key,N=131072,span=.064)
        checks.append(dict(band=band,max_ASM=worst['ASM'],worst_nm=nm,worst_input=key,grid=err(p,fine),window=err(fine,wide),samples=len(rr)))
        nodes=sorted(set(r['nm'] for r in rr));fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(nodes,[max(r['ABCD'] for r in rr if r['nm']==nm)*100 for nm in nodes],label='ABCD max, 30 inputs')
        ax.plot(nodes,[max(r['ASM'] for r in rr if r['nm']==nm)*100 for nm in nodes],label='ASM max, 30 inputs')
        ax.axhline(1,color='r',ls='--',label='1% target');ax.set_xlabel('Wavelength (nm)');ax.set_ylabel('Relative fixed-pixel power error (%)');ax.grid();ax.legend();fig.tight_layout();fig.savefig(F/f'{band}_dense.png',dpi=180);plt.close(fig)
    (R/'dense_validation.json').write_text(json.dumps(checks,indent=2));print(checks,flush=True)
if __name__=='__main__':main()
