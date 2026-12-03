import json,csv
import numpy as np
from core import *
def main():
    designs=json.loads((R/'prescriptions.json').read_text());d=designs['positive6'];assert min(d['gaps_m'])>0
    # Direct numerical integration from the ORIGINAL chirped input against chirped templates.
    xx=np.linspace(-.003,.003,12001);nodes=X.ravel();rows=[]
    for key in INPUTS:
        ans=[]
        for lo in range(0,len(nodes),64):
            nu=nodes[lo:lo+64]/K
            original=encoded(xx,key)*np.exp(1j*np.pi*GAMMA*xx*xx)
            template=np.exp(-1j*np.pi*GAMMA*xx[None,:]**2-2j*np.pi*nu[:,None]*xx[None,:])
            amp=np.trapezoid(original[None,:]*template,xx,axis=1)/np.sqrt(K);ans.extend(abs(amp)**2)
        p=(np.array(ans).reshape(X.shape)*weights).sum(1);rows.append(dict(input=key,direct_integral_relative=err(p,REF[key])))
    # Random validation fields, generated only after freezing the optical prescription.
    rng=np.random.default_rng(120226);random_inputs={};scores=[]
    for i in range(24):
        key=f'heldout_{i}'
        terms=[]
        for j in range(1+i%3):
            terms.append((complex(rng.uniform(.5,1)*np.exp(1j*rng.uniform(-np.pi,np.pi))),rng.uniform(-.00018,.00018),rng.uniform(.00016,.00032),rng.uniform(-1800,1800),rng.uniform(-3e6,3e6)))
        INPUTS[key]=terms;REF[key]=reference(key)
        random_inputs[key]=[[[c.real,c.imag],d,w,f,g] for c,d,w,f,g in terms]
        for nm in np.unique(np.r_[np.linspace(380,780,33),488,633]):
            A,B,_,_=matrix(d,nm);p,_=wave(d,nm,key)
            scores.append(dict(input=key,nm=nm,ABCD=err(reference(key,nm*1e-9*B[0],A[0]),REF[key]),ASM=err(p,REF[key])))
    (R/'independent_inputs.json').write_text(json.dumps(random_inputs,indent=2))
    with (R/'heldout_scores.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=scores[0]);wr.writeheader();wr.writerows(scores)
    assert max(r['direct_integral_relative'] for r in rows)<1e-9
    (R/'digital_checks.json').write_text(json.dumps(rows,indent=2));print('heldout max',max(r['ASM'] for r in scores),flush=True)
    # Show correlation compression and mismatch from a fixed chirp template.
    outputs=np.load(R/'outputs.npz');xx=(ED[:-1]+ED[1:])/2
    fig,ax=plt.subplots(3,2,figsize=(10,8))
    for row,key in enumerate(['matched','mismatch','coherent']):
        ref=REF[key];p=outputs[f'visible_380_{key}'];ax[row,0].plot(xx*1000,ref,label='Digital correlation power');ax[row,0].plot(xx*1000,p,'--',label='ASM 380 nm');ax[row,0].set_title(key)
        ax[row,1].plot(xx*1000,p-ref,label='Absolute residual')
        for a in ax[row]:a.set_xlabel('Detector coordinate (mm)');a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(F/'answers.png',dpi=170)
    print('checks complete')
if __name__=='__main__':main()
