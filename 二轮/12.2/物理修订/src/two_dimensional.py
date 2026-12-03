"""2D radial H screens, full two-channel Jones angular spectrum checks."""
import json,csv
import numpy as np
from physical import ROOT,R,F,L0,K,W,RAD,glass,dispersion,CASES,input_field,jones,err,pixels
import matplotlib.pyplot as plt
ED=np.linspace(-.001,.001,65)

def target(case):
    px=pixels(case).reshape(64,2).sum(1)
    q,w=np.polynomial.legendre.leggauss(8)
    y=(ED[:-1,None]+ED[1:,None])/2+np.diff(ED)[:,None]*q/2
    iy=np.pi*W*W/K*np.exp(-2*(np.pi*W*y/K)**2)
    py=(iy*np.diff(ED)[:,None]*w/2).sum(1)
    return py[:,None]*px[None,:]

def run2(d,nm,case,N=1024,span=.008,mode='jones'):
    x=(np.arange(N)-N//2)*span/N; dx=span/N; rr=x[:,None]**2+x[None,:]**2
    amp=np.exp(-x[:,None]**2/W**2)*input_field(x,case)[None,:]
    u=np.array([amp,np.zeros_like(amp)]);pin=np.sum(abs(u)**2)*dx*dx
    delta=np.pi*L0/(nm*1e-9) if mode=='jones' else np.pi
    u=jones(u,2*np.pi*1000*x[None,:],delta)
    freq=np.fft.fftfreq(N,dx);v=(nm*1e-9)**2*(freq[:,None]**2+freq[None,:]**2)
    mask=rr<=RAD**2
    for j,(aa,bb,z) in enumerate(zip(d['a'],d['b'],d['gaps'])):
        sigma=-1 if j%2==0 else 1
        u*=mask;u=jones(u,-np.pi*bb*rr/L0/sigma,delta)
        u*=np.exp(-1j*np.pi*aa*dispersion(nm)*rr/(nm*1e-9))
        if mode=='jones':u*=1-((glass(nm)-1)/(glass(nm)+1))**2
        H=np.exp(-2j*np.pi*z/(nm*1e-9)*v/(1+np.sqrt((1-v).astype(complex))))
        u=np.fft.ifft2(np.fft.fft2(u,axes=(-2,-1))*H,axes=(-2,-1))
    I=np.sum(abs(u)**2,axis=0)
    # Integrate first in x, then y, using fixed detector edges.
    cx=np.c_[np.zeros(N),np.cumsum((I[:,1:]+I[:,:-1])*.5*dx,axis=1)]
    px=np.array([np.diff(np.interp(ED,x,row)) for row in cx])
    cy=np.vstack([np.zeros(64),np.cumsum((px[1:]+px[:-1])*.5*dx,axis=0)])
    out=np.array([np.diff(np.interp(ED,x,cy[:,i])) for i in range(64)]).T
    return out,float(np.sum(I)*dx*dx/pin)

def main():
    designs=json.loads((R/'designs.json').read_text());rows=[];outputs={}
    for label,band in [('narrow',(488,633)),('visible',(380,780))]:
        for n in [2,4]:
            key=f'{label}_{n}';d=designs[key]
            for nm in band:
                for case in [1,2]:
                    ref=target(case);coarse,_=run2(d,nm,case);fine,eta=run2(d,nm,case,2048)
                    rows.append(dict(design=key,nm=nm,input=case,error=err(fine,ref),grid_difference=err(coarse,fine),throughput=eta))
                    outputs[f'{key}_{nm}_{case}']=fine
                    print(rows[-1],flush=True)
    # Separate enlarged-window test on the highest-error case at unchanged fine spacing.
    worst=max(rows,key=lambda r:r['error']);key=worst['design'];nm=worst['nm'];case=worst['input']
    # Coarse spatial pitch .008/1024 maintained while doubling the window.
    co,_=run2(designs[key],nm,case);wide,_=run2(designs[key],nm,case,2048,.016)
    (R/'2d_window.json').write_text(json.dumps(dict(design=key,nm=nm,input=case,relative=err(co,wide)),indent=2))
    with (R/'2d.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    np.savez_compressed(R/'2d_outputs.npz',**outputs)
    ref=target(case);out=outputs[f'{key}_{nm}_{case}'];vmax=max(ref.max(),out.max())
    fig,ax=plt.subplots(1,3,figsize=(11,3.3))
    for a,im,title in zip(ax,[ref,out,out-ref],['Digital pixel power','Jones ASM pixel power','Residual']):
        m=a.imshow(im,origin='lower',extent=[-1,1,-1,1],cmap='viridis' if title!='Residual' else 'RdBu_r',vmin=0 if title!='Residual' else -abs(out-ref).max(),vmax=vmax if title!='Residual' else abs(out-ref).max());fig.colorbar(m,ax=a);a.set_title(title);a.set_xlabel('X (mm)');a.set_ylabel('Y (mm)')
    fig.suptitle(f'{key}, {nm} nm, input {case}');fig.tight_layout();fig.savefig(F/'2d_residual.png',dpi=170)

if __name__=='__main__':main()
