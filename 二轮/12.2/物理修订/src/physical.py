"""Independent physical-model audit. No imports from the previous study."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'; F=ROOT/'figures'
L0=560.5e-9; B0=.1; K=L0*B0; W=100e-6; RAD=.001
CASES=[[(1,0,0)],[(1,0,5000)],[(1,-80e-6,2000),(.7j,80e-6,-2000)]]
EDGES=np.linspace(-.001,.001,129)
QX,QW=np.polynomial.legendre.leggauss(4)
XP=((EDGES[:-1]+EDGES[1:])/2)[:,None]+np.diff(EDGES)[:,None]*QX/2
WEIGHTS=np.diff(EDGES)[:,None]*QW/2

def glass(nm):
    l=np.asarray(nm)*.001; x=l*l
    return np.sqrt(1+sum(b*x/(x-c) for b,c in zip([1.03961212,.231792344,1.01046945],[.00600069867,.0200179144,103.560653])))
def dispersion(nm): return (glass(nm)-1)/(glass(L0*1e9)-1)
def unpack(v):
    n=len(v)//3; a=v[:n]/B0; b=v[n:2*n]/B0
    weights=np.exp(np.r_[v[2*n:-1],0]); weights/=sum(weights)
    length=v[-1]*B0
    gaps=.005+(length-.005*n)*weights
    return a,b,gaps
def mat(a,b,gaps,nm,dispersive=True):
    nm=np.atleast_1d(nm); A=np.ones(len(nm)); D=A.copy(); B=np.zeros(len(nm)); C=B.copy()
    g=dispersion(nm) if dispersive else np.ones(len(nm))
    for aa,bb,z in zip(a,b,gaps):
        p=aa*g+bb*nm*1e-9/L0; C,D=C-p*A,D-p*B; A,B=A+z*C,B+z*D
    return A,B,C,D
def density(x,case,s=K,A=0):
    s=np.asarray(s)[...,None]; A=np.asarray(A)[...,None]; x=np.asarray(x).ravel()
    q=1/W**2-1j*np.pi*A/s; ans=np.zeros(np.broadcast_shapes(q.shape,x.shape),complex)
    for c,d,f in CASES[case]:
        h=2*d/W**2+2j*np.pi*(f+1000-x/s)
        ans+=c*np.sqrt(np.pi/q)*np.exp(-d*d/W**2+h*h/(4*q))
    return abs(ans)**2/abs(s)
def pixels(case,s=K,A=0):
    d=density(XP,case,s,A)
    return (d.reshape(d.shape[:-1]+(128,4))*WEIGHTS).sum(-1)
REF=np.array([pixels(c) for c in range(3)])
def err(p,r): return float(np.linalg.norm(p-r)/np.linalg.norm(r))
def input_field(x,case,encoded=False):
    return sum(c*np.exp(-(x-d)**2/W**2+2j*np.pi*(f+(1000 if encoded else 0))*x) for c,d,f in CASES[case])

def fit(n,band):
    nm=np.linspace(*band,17); rng=np.random.default_rng(20261202+n)
    def residual(v):
        a,b,z=unpack(v); A,B,_,_=mat(a,b,z,nm); s=nm*1e-9*B
        if np.any(abs(s)<K*1e-8): s=np.where(abs(s)<K*1e-8,K*1e-8,s)
        return np.concatenate([(pixels(c,s,A)-REF[c]).ravel()/np.linalg.norm(REF[c]) for c in range(3)])
    starts=[]
    for i in range(4):
        a=np.full(n,1/n) if i==0 else rng.normal(.3,.7,n)
        b=np.zeros(n) if i==0 else rng.normal(0,.5,n)
        starts.append(np.r_[a,b,np.zeros(n-1),1.0 if n==1 else 1.8])
    bounds=(np.r_[np.full(2*n,-5.),np.full(n-1,-3.),max(.3,.05*n+.01)],np.r_[np.full(2*n,5.),np.full(n-1,3.),2.])
    solutions=[]
    for start in starts:
        sol=least_squares(residual,start,bounds=bounds,max_nfev=500,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        a,b,z=unpack(sol.x); A,B,_,_=mat(a,b,z,nm)
        scores=[max(np.linalg.norm(pixels(c,nm*1e-9*B,A)-REF[c],axis=1)/np.linalg.norm(REF[c])) for c in range(3)]
        solutions.append((max(scores),sol.x,sol.nfev))
    score,v,_=min(solutions,key=lambda r:r[0]); a,b,z=unpack(v)
    return dict(a=a.tolist(),b=b.tolist(),gaps=z.tolist(),seed=20261202+n,train_max=score,runs=[dict(score=s,nfev=k) for s,v,k in solutions])

def jones(u,phase,delta):
    c=np.cos(delta/2); s=1j*np.sin(delta/2)
    return np.array([c*u[0]+s*np.exp(-1j*phase)*u[1],s*np.exp(1j*phase)*u[0]+c*u[1]])

def wave(des,nm,case,mode='jones',N=65536,span=.016,ret_error=0.,decenter=0.,pitch=0.,fresnel=False,slab=0.,coated=False):
    x=(np.arange(N)-N//2)*span/N; dx=span/N; f=np.fft.fftfreq(N,dx); lam=nm*1e-9
    u=np.array([input_field(x,case),np.zeros(N,complex)]); pin=np.sum(abs(u)**2)*dx
    delta=np.pi if mode!='jones' else np.pi*L0/lam*(1+ret_error)
    u=jones(u,2*np.pi*1000*x,delta); edge=0.; clipped=0.
    a,b,z=np.array(des['a']),np.array(des['b']),np.array(des['gaps'])
    for j,(aa,bb,zz) in enumerate(zip(a,b,z)):
        xx=x-decenter*(1 if j%2==0 else -1)
        xxpb=np.round(xx/pitch)*pitch if pitch else xx
        mask=abs(xx)<=RAD
        before=np.sum(abs(u)**2)*dx; u*=mask; clipped+=before-np.sum(abs(u)**2)*dx
        # Starting helicity entering H1 is 1 after the encoder conversion.
        sigma=-1 if j%2==0 else 1
        phase=-np.pi*bb*xxpb**2/L0/sigma
        u=jones(u,phase,delta)
        g=1 if mode=='affine' else dispersion(nm)
        u*=np.exp(-1j*np.pi*aa*g*xx**2/lam)
        if mode=='jones' and not coated:
            # Two uncoated air/glass surfaces per hybrid module. Bulk absorption omitted.
            reflect=((glass(nm)-1)/(glass(nm)+1))**2
            u*=1-reflect
        v=(lam*f)**2
        phaseH=-np.pi*zz*lam*f*f if fresnel else -2*np.pi*zz/lam*v/(1+np.sqrt((1-v).astype(complex)))
        if slab:
            ni=glass(nm)
            phaseH+=-2*np.pi*slab/lam*v/(ni+np.sqrt((ni*ni-v).astype(complex)))
        u=np.fft.ifft(np.fft.fft(u,axis=-1)*np.exp(1j*phaseH),axis=-1)
        edge=max(edge,float(np.sum(abs(u[:,abs(x)>.45*span])**2)*dx/pin))
    I=np.sum(abs(u)**2,axis=0) # Polarization-insensitive detector, no hidden analyzer.
    # Fixed pixel integrals via cumulative trapezoidal quadrature.
    cum=np.r_[0,np.cumsum((I[:-1]+I[1:])*.5*dx)]
    out=np.diff(np.interp(EDGES,x,cum))
    return out,dict(throughput=float(np.sum(abs(u)**2)*dx/pin),clipped=float(clipped/pin),edge=edge)

def main():
    designs={}; summaries=[]; surfaces=[]
    for label,band in [('narrow',(488,633)),('visible',(380,780))]:
        for n in range(1,5):
            d=fit(n,band); designs[f'{label}_{n}']=d
            nm=np.linspace(*band,401); A,B,_,_=mat(d['a'],d['b'],d['gaps'],nm)
            e=max(max(np.linalg.norm(pixels(c,nm*1e-9*B,A)-REF[c],axis=1)/np.linalg.norm(REF[c])) for c in range(3))
            summaries.append(dict(design=f'{label}_{n}',ABCD=e,length=sum(d['gaps'])))
            for j,(a,b,z) in enumerate(zip(d['a'],d['b'],d['gaps'])):
                curvature=a/(glass(L0*1e9)-1)
                surfaces.append(dict(design=f'{label}_{n}',surface=j+1,a=a,b=b,gap_mm=z*1000,curvature_per_m=curvature,sag_um=abs(curvature)*RAD**2/2*1e6,slope=abs(curvature)*RAD,PB_edge_period_um=(L0/(abs(b)*RAD)*1e6 if abs(b)>1e-12 else 1e20),p_min=min(a*dispersion(nm)+b*nm*1e-9/L0),p_max=max(a*dispersion(nm)+b*nm*1e-9/L0)))
            print(summaries[-1],flush=True)
            (R/'designs.json').write_text(json.dumps(designs,indent=2))
    def csvsave(name,rows):
        with (R/name).open('w',newline='') as file:
            w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    csvsave('ABCD.csv',summaries);csvsave('surfaces.csv',surfaces)
    rows=[]; outs={'pixel_edges_m':EDGES,'reference':REF}; checks=[]
    for key,d in designs.items():
        band=(488,633) if key.startswith('narrow') else (380,780)
        for nm in np.linspace(*band,9):
            for c in range(3):
                for mode in ['affine','glass','jones']:
                    out,diag=wave(d,nm,c,mode)
                    rows.append(dict(design=key,nm=nm,input=c,model=mode,error=err(out,REF[c]),**diag))
                    outs[f'{key}_{nm:g}_{c}_{mode}']=out
        worst=max((r for r in rows if r['design']==key and r['model']=='jones'),key=lambda r:r['error'])
        base,_=wave(d,worst['nm'],worst['input']); fine,_=wave(d,worst['nm'],worst['input'],N=131072); wide,_=wave(d,worst['nm'],worst['input'],N=262144,span=.032)
        checks.append(dict(design=key,grid=err(base,fine),window=err(fine,wide)))
        print('Jones',key,worst['error'],checks[-1],flush=True)
    csvsave('wave.csv',rows);(R/'convergence.json').write_text(json.dumps(checks,indent=2));np.savez_compressed(R/'outputs.npz',**outs)
    sensitivity=[]
    for label in ['narrow','visible']:
        key=min((s for s in summaries if s['design'].startswith(label)),key=lambda s:s['ABCD'])['design'];d=designs[key]
        band=(488,633) if label=='narrow' else (380,780)
        for tag,kwargs in [('base',{}),('thickness_plus_1pct',{'ret_error':.01}),('decenter_2um',{'decenter':2e-6}),('PB_pitch_2um',{'pitch':2e-6})]:
            errors=[err(wave(d,nm,c,**kwargs)[0],REF[c]) for nm in np.linspace(*band,5) for c in range(3)]
            sensitivity.append(dict(design=key,perturbation=tag,max_error=max(errors)))
    csvsave('sensitivity.csv',sensitivity)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for axis,label in zip(ax,['narrow','visible']):
        for mode in ['affine','glass','jones']:
            axis.plot(range(1,5),[max(r['error'] for r in rows if r['design']==f'{label}_{n}' and r['model']==mode)*100 for n in range(1,5)],'o-',label=mode)
        axis.set_title(label);axis.set_xlabel('H surfaces');axis.set_ylabel('Worst sampled pixel power error (%)');axis.legend();axis.grid()
    fig.tight_layout();fig.savefig(F/'physical_errors.png',dpi=180)
    print('DONE',flush=True)

if __name__=='__main__':main()
