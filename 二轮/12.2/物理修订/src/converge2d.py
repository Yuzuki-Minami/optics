"""Memory-bounded Jones ASM; phase kernels evaluated in float64 row blocks.

Fields are complex64; scipy FFT preserves precision. Validate against the
independent complex128 implementation before using the finer meshes.
"""
import argparse,json,time,gc
import numpy as np
from scipy.fft import fft2,ifft2
from physical import R,F,L0,W,RAD,dispersion,glass,input_field,err
from two_dimensional import target,ED,run2
import matplotlib.pyplot as plt

def calculate(des,nm,case,N,span=.008,workers=2):
    start=time.monotonic();dx=span/N;x=(np.arange(N)-N//2)*dx;lam=nm*1e-9
    freq=np.fft.fftfreq(N,dx);delta=np.pi*L0/lam;cd=np.cos(delta/2);sd=1j*np.sin(delta/2)
    u=np.empty((N,N),np.complex64);v=np.empty_like(u);blocks=range(0,N,64)
    pin=0.
    for lo in blocks:
        sl=slice(lo,min(lo+64,N));amp=np.exp(-x[sl,None]**2/W**2)*input_field(x,case)[None,:]
        pin+=np.sum(abs(amp)**2)*dx*dx
        u[sl]=cd*amp;v[sl]=sd*np.exp(2j*np.pi*1000*x[None,:])*amp
    diag=[]
    def power_and_edge():
        power=edge=0.
        for lo in blocks:
            sl=slice(lo,min(lo+64,N));I=abs(u[sl]).astype(float)**2+abs(v[sl]).astype(float)**2
            power+=I.sum()*dx*dx
            edge+=I[(abs(x[sl,None])>.45*span)|(abs(x[None,:])>.45*span)].sum()*dx*dx
        return power/pin,edge/pin
    for j,(a,b,z) in enumerate(zip(des['a'],des['b'],des['gaps'])):
        sigma=-1 if j%2==0 else 1;reflection=((glass(nm)-1)/(glass(nm)+1))**2
        for lo in blocks:
            sl=slice(lo,min(lo+64,N));rr=x[sl,None]**2+x[None,:]**2
            phase=-np.pi*b*rr/L0/sigma;dynamic=(rr<=RAD**2)*(1-reflection)*np.exp(-1j*np.pi*a*dispersion(nm)*rr/lam)
            old=u[sl].copy()
            u[sl]=(cd*old+sd*np.exp(-1j*phase)*v[sl])*dynamic
            v[sl]=(sd*np.exp(1j*phase)*old+cd*v[sl])*dynamic
        tails=[]
        for ch in [u,v]:
            transformed=fft2(ch,overwrite_x=True,workers=workers)
            den=tail=0.
            for lo in blocks:
                sl=slice(lo,min(lo+64,N));f2=freq[sl,None]**2+freq[None,:]**2
                weight=abs(transformed[sl]).astype(float)**2;den+=weight.sum()
                tail+=weight[(abs(freq[sl,None])>.8/(2*dx))|(abs(freq[None,:])>.8/(2*dx))].sum()
                q=lam*lam*f2
                phase=-2*np.pi*z/lam*q/(1+np.sqrt((1-q).astype(complex)))
                transformed[sl]*=np.exp(1j*phase).astype(np.complex64)
            ch[:]=ifft2(transformed,overwrite_x=True,workers=workers)
            tails.append(tail/max(den,1e-300))
            del transformed
        power,edge=power_and_edge();diag.append(dict(H=j+1,total_power=power,edge_fraction=edge,spectral_tail_channels=tails))
        print(f'N={N} {nm:g}nm input={case} H{j+1}: power={power:.6f} edge={edge:.3g} tail={max(tails):.3g}',flush=True)
    integrated=np.empty((N,64),float);throughput=0.
    for lo in blocks:
        sl=slice(lo,min(lo+64,N));I=abs(u[sl]).astype(float)**2+abs(v[sl]).astype(float)**2
        throughput+=I.sum()*dx*dx
        cumulative=np.c_[np.zeros(len(I)),np.cumsum((I[:,1:]+I[:,:-1])*.5*dx,axis=1)]
        integrated[sl]=np.array([np.diff(np.interp(ED,x,row)) for row in cumulative])
    cumulative=np.vstack([np.zeros(64),np.cumsum((integrated[1:]+integrated[:-1])*.5*dx,axis=0)])
    pixels=np.array([np.diff(np.interp(ED,x,cumulative[:,i])) for i in range(64)]).T
    return pixels,dict(N=N,span=span,nm=nm,input=case,error=err(pixels,target(case)),throughput=throughput/pin,seconds=time.monotonic()-start,planes=diag)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--N',type=int,default=8192);parser.add_argument('--span',type=float,default=.008);parser.add_argument('--design',default='visible_4');parser.add_argument('--nm',type=float,default=380);parser.add_argument('--case',type=int,default=1);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    designs=json.loads((R/'designs.json').read_text());des=designs[args.design]
    if args.check:
        a,_=calculate(des,args.nm,args.case,1024);b,_=run2(des,args.nm,args.case,1024)
        diff=err(a,b);assert diff<2e-5,diff
        (R/'2d_precision_check.json').write_text(json.dumps(dict(relative_float32_float64=diff,N=1024),indent=2));print('precision check',diff,flush=True)
    out,record=calculate(des,args.nm,args.case,args.N,args.span);record['design']=args.design
    tag=f"{args.design}_{args.nm:g}_{args.case}_{args.N}_{args.span:g}"
    np.savez_compressed(R/f'converged_{tag}.npz',pixels=out,reference=target(args.case),edges=ED)
    (R/f'converged_{tag}.json').write_text(json.dumps(record,indent=2));print('RESULT',json.dumps(record),flush=True)

if __name__=='__main__':main()
