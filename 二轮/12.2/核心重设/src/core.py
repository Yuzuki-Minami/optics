from pathlib import Path
import json,csv
import numpy as np
from scipy.special import eval_chebyt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT.parents[2];R=ROOT/'results';F=ROOT/'figures'
L0=560.5e-9; B0=.2; K=L0*B0; GAMMA=8e6
ED=np.linspace(-.001,.001,129);q,w=np.polynomial.legendre.leggauss(6)
X=((ED[:-1]+ED[1:])/2)[:,None]+np.diff(ED)[:,None]*q/2;weights=np.diff(ED)[:,None]*w/2
# Independent validation inputs, never used to fit the archived matrix prescriptions.
INPUTS={
 'matched':[(1,0.,.0003,0.,0.)],
 'tilt':[(1,0.,.0003,1800.,0.)],
 'offset':[(1,.00018,.00022,-1300.,0.)],
 'mismatch':[(1,0.,.00028,900.,2e6)],
 'coherent':[(1,-.00013,.00024,1100.,0.),(.65j,.00015,.00032,-1600.,-1e6)],
 'narrow':[(1,-.00007,.00016,700.,-3e6)]}
def encoded(x,key):
    return sum(c*np.exp(-(x-d)**2/ww**2+2j*np.pi*f*x+1j*np.pi*g*x*x) for c,d,ww,f,g in INPUTS[key])
def reference(key,s=K,A=0):
    x=X.ravel();ans=np.zeros_like(x,complex)
    for c,d,ww,f,g in INPUTS[key]:
        z=1/ww**2-1j*np.pi*(g+A/s);h=2*d/ww**2+2j*np.pi*(f-x/s)
        ans+=c*np.sqrt(np.pi/z)*np.exp(-d*d/ww**2+h*h/(4*z))
    return (abs(ans).reshape(X.shape)**2/abs(s)*weights).sum(1)
REF={key:reference(key) for key in INPUTS}
def err(v,r):return float(np.linalg.norm(v-r)/np.linalg.norm(r))
def matrix(d,nm):
    t=np.atleast_1d(nm)/560.5;A=np.ones(len(t));D=A.copy();B=np.zeros(len(t));C=B.copy()
    for a,b,z in zip(d['a_per_m'],d['b_per_m'],d['gaps_m']):
        p=a+b*t;C,D=C-p*A,D-p*B;A,B=A+z*C,B+z*D
    return A,B,C,D
def wave(d,nm,key,N=32768,span=.032,exact=True):
    x=(np.arange(N)-N//2)*span/N;dx=span/N;freq=np.fft.fftfreq(N,dx);lam=nm*1e-9
    # Explicit physical PB conjugate template; input contains the matching chirp.
    inp=encoded(x,key)*np.exp(1j*np.pi*GAMMA*x*x)
    u=inp*np.exp(-1j*np.pi*GAMMA*x*x)
    u,diag=propagate_field(d,nm,u,span,exact)
    I=abs(u)**2;cum=np.r_[0,np.cumsum((I[:-1]+I[1:])*.5*dx)]
    return np.diff(np.interp(ED,x,cum)),diag

def propagate_field(d,nm,field,span=.032,exact=True):
    """Arbitrary 1D complex field AFTER the existing PB template cancellation.

    Returns complex amplitude, preserving the archived six-screen ASM model.
    No inverse transform, modulation, aperture or phase compensation is added.
    """
    u=np.array(field,dtype=complex,copy=True)
    if u.ndim!=1:raise ValueError('propagate_field expects a 1D field')
    N=len(u);x=(np.arange(N)-N//2)*span/N;dx=span/N
    freq=np.fft.fftfreq(N,dx);lam=nm*1e-9
    pin=np.sum(abs(u)**2)*dx;edge=tail=0.
    if pin==0:return u,dict(edge=0.,tail=0.,power_ratio=0.)
    for a,b,z in zip(d['a_per_m'],d['b_per_m'],d['gaps_m']):
        u*=np.exp(-1j*np.pi*(a+b*nm/560.5)*x*x/lam)
        spec=np.fft.fft(u);tail=max(tail,float(np.sum(abs(spec[abs(freq)>.8/(2*dx)])**2)/np.sum(abs(spec)**2)))
        v=(lam*freq)**2
        phase=-2*np.pi*z/lam*v/(1+np.sqrt((1-v).astype(complex))) if exact else -np.pi*z*lam*freq**2
        u=np.fft.ifft(spec*np.exp(1j*phase));edge=max(edge,float(np.sum(abs(u[abs(x)>.45*span])**2)*dx/pin))
    I=abs(u)**2
    return u,dict(edge=edge,tail=tail,power_ratio=float(I.sum()*dx/pin))
def propagate_field_2d(d,nm,field,span=.008,exact=True):
    """Radial six-screen scalar ASM, square 2D grid, complex128.

    Full radial square-root kernel couples x/y. Carrier piston is omitted,
    consistently with propagate_field. Row blocks bound temporary memory.
    """
    from scipy import fft
    u=np.array(field,dtype=complex,copy=True)
    if u.ndim!=2 or u.shape[0]!=u.shape[1]:raise ValueError('Expected square 2D field')
    N=u.shape[0];dx=span/N;x=(np.arange(N)-N//2)*dx
    freq=fft.fftfreq(N,dx);lam=nm*1e-9
    pin=float(np.vdot(u,u).real)*dx**2
    if pin==0:return u,dict(edge=0.,tail=0.,power_ratio=0.)
    edge=tail=0.;block=64
    for a,b,z in zip(d['a_per_m'],d['b_per_m'],d['gaps_m']):
        screen=np.exp(-1j*np.pi*(a+b*nm/560.5)*x*x/lam)
        u*=screen[:,None];u*=screen[None,:]
        spec=fft.fft2(u,overwrite_x=True,workers=2)
        total=high=0.
        for start in range(0,N,block):
            sl=slice(start,min(N,start+block))
            f2=freq[sl,None]**2+freq[None,:]**2
            power=abs(spec[sl])**2;total+=float(power.sum())
            high+=float(power[f2>(.8/(2*dx))**2].sum())
            v=lam**2*f2
            phase=-2*np.pi*z/lam*v/(1+np.sqrt((1-v).astype(complex))) if exact else -np.pi*z*lam*f2
            spec[sl]*=np.exp(1j*phase)
        tail=max(tail,high/total if total else 0.)
        u=fft.ifft2(spec,overwrite_x=True,workers=2)
        band=abs(x)>.45*span
        ep=float((abs(u[band,:])**2).sum()+(abs(u[~band][:,band])**2).sum())*dx**2/pin
        edge=max(edge,ep)
    return u,dict(edge=edge,tail=tail,power_ratio=float(np.vdot(u,u).real)*dx**2/pin)

def main():
    old=BASE/'一轮/2026-10-27';specs=json.loads((old/'results/optics/prescriptions.json').read_text())
    for n in [6,8]:specs[f'positive{n}']=json.loads((old/f'full_visible_380_780/results/optics/fullband_positive{n}.json').read_text())
    designs={}
    for key,d in specs.items():
        if min(d['gaps_m'])<=0:continue
        scale=B0/(d.get('B0_mm',20)*.001)
        designs[key]={k:([v/scale for v in d[k]] if k!='gaps_m' else [v*scale for v in d[k]]) for k in ['a_per_m','b_per_m','gaps_m']}
        designs[key]['source']=str(old/'results/optics/prescriptions.json') if key.startswith('hybrid') else str(old/f'full_visible_380_780/results/optics/fullband_{key}.json')
    (R/'prescriptions.json').write_text(json.dumps(designs,indent=2))
    rows=[];traces={};selected={}
    for band,ends in [('narrow',(488,633)),('visible',(380,780))]:
        nm=np.linspace(*ends,401)
        for key,d in designs.items():
            A,B,_,_=matrix(d,nm);e=np.array([[err(reference(case,s,a),REF[case]) for case in INPUTS] for s,a in zip(nm*1e-9*B,A)])
            row=dict(band=band,design=key,N=len(d['gaps_m']),ABCD_max=float(e.max()),scale_max=float(max(abs(nm*1e-9*B/K-1))),A_max=float(max(abs(A))),chebyshev=1/abs(eval_chebyt(len(d['gaps_m']),sum(ends)/(ends[1]-ends[0]))))
            rows.append(row);traces[band+'_'+key]=e;print(row,flush=True)
        passing=[r for r in rows if r['band']==band and r['ABCD_max']<.008]
        if passing:selected[band]='positive6' if band=='narrow' else min(passing,key=lambda r:r['N'])['design']
    with (R/'matrix_scores.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    np.savez_compressed(R/'paraxial_curves.npz',**traces)
    (R/'selected.json').write_text(json.dumps(selected,indent=2))
    wave_rows=[];outputs={'edges_m':ED,**{'ideal_'+key:v for key,v in REF.items()}};conv=[]
    for band,key in selected.items():
        ends=(488,633) if band=='narrow' else (380,780);d=designs[key]
        for nm in np.linspace(*ends,33):
            for case in INPUTS:
                p,diag=wave(d,nm,case);fres,_=wave(d,nm,case,exact=False);A,B,_,_=matrix(d,nm)
                wave_rows.append(dict(band=band,design=key,nm=nm,input=case,ASM=err(p,REF[case]),ABCD=err(reference(case,nm*1e-9*B[0],A[0]),REF[case]),Fresnel_ABCD=err(fres,reference(case,nm*1e-9*B[0],A[0])),**diag))
                outputs[f'{band}_{nm:g}_{case}']=p
        worst=max((r for r in wave_rows if r['band']==band),key=lambda r:r['ASM'])
        p,_=wave(d,worst['nm'],worst['input']);fine,_=wave(d,worst['nm'],worst['input'],N=65536);wide,_=wave(d,worst['nm'],worst['input'],N=131072,span=.064)
        conv.append(dict(band=band,nm=worst['nm'],input=worst['input'],grid=err(p,fine),window=err(fine,wide)))
        print('ASM',band,max(r['ASM'] for r in wave_rows if r['band']==band),conv[-1],flush=True)
    if wave_rows:
        with (R/'wave_scores.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=wave_rows[0]);wr.writeheader();wr.writerows(wave_rows)
    np.savez_compressed(R/'outputs.npz',**outputs);(R/'convergence.json').write_text(json.dumps(conv,indent=2))
    for band,key in selected.items():
        ends=(488,633) if band=='narrow' else (380,780);fig,ax=plt.subplots(figsize=(7,4))
        for j,case in enumerate(INPUTS):ax.plot(np.linspace(*ends,401),traces[band+'_'+key][:,j]*100,label=case)
        rr=[r for r in wave_rows if r['band']==band];nodes=sorted(set(r['nm'] for r in rr));ax.plot(nodes,[max(r['ASM'] for r in rr if r['nm']==nm)*100 for nm in nodes],'k.',label='ASM max')
        ax.axhline(1,color='r',ls='--');ax.set_xlabel('Wavelength (nm)');ax.set_ylabel('Relative pixel power error (%)');ax.legend(fontsize=8);ax.grid();fig.tight_layout();fig.savefig(F/f'{band}_errors.png',dpi=180);plt.close(fig)
    print('DONE',selected,flush=True)
if __name__=='__main__':main()
