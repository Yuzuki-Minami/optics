import csv,json
import numpy as np
from physical import *

def save(name,rows):
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    old=json.loads((ROOT.parent/'results/designs.json').read_text());audit=[]
    for key,d in old.items():
        band=(488,633) if key.startswith('narrow') else (380,780);nm=np.linspace(*band,401)
        for j,(a,b) in enumerate(zip(d['a_per_m'],d['b_per_m'])):
            g=dispersion(nm);p=a*g+b*nm*1e-9/L0;c=a/(glass(L0*1e9)-1)
            audit.append(dict(design=key,H=j+1,a=a,b=b,glass_correction_max_per_m=max(abs(a*(g-1))),sag_at_1mm_um=abs(c)*.5,candidate_edge_slope=abs(c)*.001,PB_edge_period_um=L0/(max(abs(b),1e-20)*.001)*1e6,pmin=min(p),pmax=max(p),status='geometry-only; retardance and fabrication unqualified'))
    save('previous_p_audit.csv',audit)
    d=json.loads((R/'designs.json').read_text());rows=[]
    for label,band in [('narrow',(488,633)),('visible',(380,780))]:
        for n in [2,4]:
            key=f'{label}_{n}'
            for mode,kw in [('uncoated',{}),('ideal_AR',{'coated':True}),('substrate_0_5mm',{'slab':.0005})]:
                errors=[err(wave(d[key],nm,c,**kw)[0],REF[c]) for nm in [band[0],560.5,band[1]] for c in [0,1,2]]
                rows.append(dict(design=key,scenario=mode,max_error=max(errors)))
    save('engineering.csv',rows)
    budget=[]
    for n in [2,3,4]:
        for c in range(3):
            # Reference pixel sum approximates full input power (tails negligible for this input set).
            P=REF[c].sum();q=np.linalg.norm(REF[c])/P;M=n+1;budget.append(dict(N=n,input=c,relative_L2_budget=.01,retardance_uniform_error_rad=.01*q/M,orientation_uniform_error_rad=.01*q/(4*M),wavefront_uniform_error_nm=380*.01*q/(4*np.pi*M)))
    save('sufficient_tolerance_budgets.csv',budget)
    print(rows)

if __name__=='__main__':main()
