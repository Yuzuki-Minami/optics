"""Relay-free cylindrical PB Fourier-power benchmark. SI units throughout."""
from pathlib import Path
import json, csv, platform
import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_chebyt
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'; F=ROOT/'figures'
L0=560.5e-9; B0=.1; K=L0*B0; LENGTH=.2
W=100e-6; CARRIER=1000.
CASES={'gaussian':[(1,0.,0.)], 'tilt':[(1,0.,5000.)],
       'coherent_pair':[(1,-80e-6,2000.),(.7j,80e-6,-2000.)]}

def matrix(par,t):
    n=len(par)//2; t=np.atleast_1d(t); a,b=par[:n],par[n:]
    A=np.ones_like(t); B=np.zeros_like(t); C=B.copy(); D=A.copy()
    z=LENGTH/n/B0
    for aj,bj in zip(a,b):
        p=aj+bj*t
        C,D=C-p*A,D-p*B
        A,B=A+z*C,B+z*D
    return A,B,C,D  # B physical = B*B0; C physical = C/B0

def fit(n,band):
    t=np.linspace(*band,41)*1e-9/L0
    def fun(p):
        A,B,_,_=matrix(p,t)
        return np.r_[A, t*B-1]
    rng=np.random.default_rng(122+n)
    seeds=[np.r_[np.full(n,.5/n),np.zeros(n)]]
    seeds += [rng.normal(0,1,2*n) for _ in range(5)]
    best=None; runs=[]
    for seed in seeds:
        sol=least_squares(fun,np.clip(seed,-2.9,2.9),bounds=(-3,3),max_nfev=1800,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        loss=float(np.max(np.abs(fun(sol.x))))
        runs.append({'max_joint_residual':loss,'nfev':sol.nfev})
        if best is None or loss<best[0]: best=(loss,sol.x)
    return best[1],runs

def field(x,case):
    return sum(c*np.exp(-(x-d)**2/W**2+2j*np.pi*(f+CARRIER)*x) for c,d,f in CASES[case])

def analytic(X,case,s=K,A=0):
    # Gaussian integral, independent of FFT propagation and numerical Fourier scaling.
    q=1/W**2-1j*np.pi*A/s
    out=np.zeros_like(X,dtype=complex)
    for c,d,f in CASES[case]:
        h=2*d/W**2+2j*np.pi*(f+CARRIER-X/s)
        out+=c*np.sqrt(np.pi/q)*np.exp(-d*d/W**2+h*h/(4*q))
    return np.abs(out)**2/abs(s)

X=np.linspace(-1e-3,1e-3,2049)
def err(v,ref): return float(np.linalg.norm(v-ref)/np.linalg.norm(ref))

def propagate(p,nm,case,N=65536,span=.016,exact=True):
    x=(np.arange(N)-N//2)*span/N; dx=span/N
    f=np.fft.fftfreq(N,dx); lam=nm*1e-9; n=len(p)//2; z=LENGTH/n
    u=field(x,case); pin=float(np.sum(abs(u)**2)*dx)
    if exact:
        v=(lam*f)**2
        # Rationalized sqrt avoids catastrophic cancellation near f=0.
        root=np.sqrt((1-v).astype(complex))
        H=np.exp(-2j*np.pi*z/lam*v/(1+root))
    else: H=np.exp(-1j*np.pi*z*lam*f*f)
    edge=0.; tail=0.
    for j in range(n):
        power=(p[j]+p[n+j]*nm*1e-9/L0)/B0
        u*=np.exp(-1j*np.pi*power*x*x/lam)
        spec=np.fft.fft(u)
        tail=max(tail,float(np.sum(abs(spec[np.abs(f)>.8/(2*dx)])**2)/np.sum(abs(spec)**2)))
        u=np.fft.ifft(spec*H)
        edge=max(edge,float(np.sum(abs(u[np.abs(x)>.45*span])**2)*dx/pin))
    I=np.interp(X,x,abs(u)**2)
    return I,dict(power_ratio=float(np.sum(abs(u)**2)*dx/pin),edge_fraction=edge,nyquist_tail=tail)

def run():
    designs={}; rows=[]; traces={}; bounds=[]
    for label,band in [('narrow',(488,633)),('visible',(380,780))]:
        ts=np.linspace(*band,801)*1e-9/L0
        for n in range(1,7):
            p,runs=fit(n,band); A,B,C,D=matrix(p,ts)
            e=np.array([[err(analytic(X,c,t*b*K,a),analytic(X,c)) for c in CASES] for t,b,a in zip(ts,B,A)])
            lb=1/abs(eval_chebyt(n,sum(band)/(band[1]-band[0])))
            row=dict(band=label,N=n,scale_bound=lb,scale_max=float(max(abs(ts*B-1))),A_max=float(max(abs(A))),calc_max=float(e.max()),det_error=float(max(abs(A*D-B*C-1))))
            rows.append(row); bounds.append(lb)
            designs[f'{label}_{n}']=dict(parameters=p.tolist(),a_per_m=(p[:n]/B0).tolist(),b_per_m=(p[n:]/B0).tolist(),gaps_m=[LENGTH/n]*n,runs=runs)
            traces[f'{label}_{n}']=e
            print(row,flush=True)
    (R/'designs.json').write_text(json.dumps(designs,indent=2))
    with (R/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    np.savez_compressed(R/'paraxial_traces.npz',**traces)
    wave=[]; data={'X_m':X}
    for c in CASES: data[f'ideal_{c}']=analytic(X,c)
    for label,band in [('narrow',(488,633)),('visible',(380,780))]:
        for n in range(1,7):
            p=np.array(designs[f'{label}_{n}']['parameters'])
            for nm in np.linspace(*band,17):
                A,B,_,_=matrix(p,nm*1e-9/L0)
                for c in CASES:
                    ref=analytic(X,c); par=analytic(X,c,nm*1e-9*B[0]*B0,A[0])
                    asm,diag=propagate(p,nm,c); fres,_=propagate(p,nm,c,exact=False)
                    wave.append(dict(band=label,N=n,nm=nm,input=c,ABCD=err(par,ref),ASM=err(asm,ref),Fresnel_ABCD=err(fres,par),ASM_Fresnel=err(asm,fres),**diag))
                    if nm in band:
                        key=f'{label}_{n}_{nm:g}_{c}'
                        data[key+'_ASM']=asm; data[key+'_ABCD']=par
            print('wave',label,n,flush=True)
    with (R/'wave.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=wave[0]); w.writeheader(); w.writerows(wave)
    np.savez_compressed(R/'outputs.npz',**data)
    conv=[]
    for label,band in [('narrow',(488,633)),('visible',(380,780))]:
        # Verify the worst sampled wavelength/input for every layer count.
        for n in range(1,7):
            worst=max((r for r in wave if r['band']==label and r['N']==n),key=lambda r:r['ASM'])
            p=np.array(designs[f'{label}_{n}']['parameters']); nm=worst['nm']; c=worst['input']
            base,_=propagate(p,nm,c); fine,_=propagate(p,nm,c,131072); wide,_=propagate(p,nm,c,262144,.032)
            conv.append(dict(band=label,N=n,nm=nm,input=c,grid=err(base,fine),window=err(fine,wide)))
    (R/'convergence.json').write_text(json.dumps(conv,indent=2))
    (R/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,L0=L0,B0=B0,K=K,length=LENGTH,w=W,PB_carrier=CARRIER,seed=122),indent=2))
    for label in ['narrow','visible']:
        rr=[r for r in rows if r['band']==label]
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        ax[0].semilogy(range(1,7),[r['scale_bound'] for r in rr],'o-',label='Chebyshev scale lower bound')
        ax[0].semilogy(range(1,7),[r['scale_max'] for r in rr],'s-',label='Physical matrix scale residual')
        ax[1].semilogy(range(1,7),[r['calc_max'] for r in rr],'o-',label='ABCD (801 wavelengths)')
        ax[1].semilogy(range(1,7),[max(r['ASM'] for r in wave if r['band']==label and r['N']==n) for n in range(1,7)],'s-',label='ASM (17 wavelengths)')
        for a in ax: a.set_xlabel('Number of H surfaces'); a.set_ylabel('Relative error'); a.legend(fontsize=8); a.grid()
        fig.tight_layout(); fig.savefig(F/f'{label}_layers.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(3,2,figsize=(10,9))
    for j,c in enumerate(CASES):
        ref=data[f'ideal_{c}']; key=f'visible_6_780_{c}'
        for suf in ['ASM','ABCD']: ax[j,0].plot(X*1e3,data[key+'_'+suf],label=suf)
        ax[j,0].plot(X*1e3,ref,'k--',label='Digital answer'); ax[j,0].set_title(c); ax[j,0].set_ylabel('Power density (input amplitude fixed)')
        ax[j,1].plot(X*1e3,data[key+'_ASM']-ref,label='ASM - digital'); ax[j,1].plot(X*1e3,data[key+'_ABCD']-ref,label='ABCD - digital')
        for a in ax[j]: a.set_xlabel('Detector X (mm)'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F/'answers_residuals.png',dpi=180); plt.close(fig)
    print('DONE',flush=True)

if __name__=='__main__': run()
