"""Independent analytic checks and continuous polynomial scale certificates."""
import json
import numpy as np
from numpy.polynomial import Polynomial as P
from scipy.special import eval_chebyt
from study import ROOT,R,L0,B0,K,LENGTH,W,CASES,field,analytic,propagate,err,X

def polynomial_matrix(p):
    n=len(p)//2; A,B,C,D=P([1]),P([0]),P([0]),P([1]); z=LENGTH/n/B0
    for j in range(n):
        power=P([p[j],p[n+j]])
        C,D=C-power*A,D-power*B
        A,B=A+z*C,B+z*D
    return A,B,C,D

def continuous_abs_max(poly,lo,hi):
    roots=poly.deriv().roots()
    nodes=[lo,hi]+[float(z.real) for z in roots if abs(z.imag)<1e-8 and lo<z.real<hi]
    vals=np.abs(poly(nodes)); j=np.argmax(vals)
    return float(vals[j]),float(nodes[j])

def main():
    designs=json.loads((R/'designs.json').read_text()); cert=[]
    for key,d in designs.items():
        label,n=key.split('_'); n=int(n); band=(488,633) if label=='narrow' else (380,780)
        A,B,C,D=polynomial_matrix(d['parameters']); residual=P([0,1])*B-1
        scale,t=continuous_abs_max(residual,band[0]*1e-9/L0,band[1]*1e-9/L0)
        lb=1/abs(eval_chebyt(n,sum(band)/(band[1]-band[0])))
        # Rigorous full-line Gaussian witness bound, not finite-camera bound.
        intensity_lb=np.sqrt(-np.expm1(-(2*np.pi*W*6000*lb)**2)/2)
        cert.append(dict(design=key,continuous_scale_max=scale,worst_nm=t*L0*1e9,scale_lower_bound=lb,full_line_gaussian_L2_lower_bound=float(intensity_lb),B_polynomial=B.coef.tolist(),A_polynomial=A.coef.tolist()))
    (R/'certificates.json').write_text(json.dumps(cert,indent=2))
    # Direct quadrature of Collins input integral at fixed detector coordinates.
    xin=np.linspace(-.001,.001,40001); xo=np.linspace(-.0006,.0006,97)
    quadrature=[]
    for case in CASES:
        s=K*1.03; A=.025
        amp=np.trapezoid(field(xin,case)[None,:]*np.exp(1j*np.pi*A*xin[None,:]**2/s-2j*np.pi*xo[:,None]*xin[None,:]/s),xin,axis=1)/np.sqrt(s)
        quadrature.append(err(abs(amp)**2,analytic(xo,case,s,A)))
    # Free-space Gaussian: exact paraxial beam width and norm, with no lenses.
    N=32768; span=.008; x=(np.arange(N)-N//2)*span/N; dx=span/N
    f=np.fft.fftfreq(N,dx); z=.2; lam=633e-9
    u=np.exp(-x*x/W**2); fres=np.fft.ifft(np.fft.fft(u)*np.exp(-1j*np.pi*lam*z*f*f))
    wz=W*np.sqrt(1+(lam*z/(np.pi*W*W))**2)
    ref=W/wz*np.exp(-2*x*x/wz**2)
    gaussian=err(abs(fres)**2,ref)
    # Single FFT eigenmode checks exact-ASM transfer phase/sign.
    j=11; mode=np.exp(2j*np.pi*j*np.arange(N)/N); v=(lam*f)**2
    H=np.exp(-2j*np.pi*z/lam*v/(1+np.sqrt((1-v).astype(complex))))
    plane=float(np.max(abs(np.fft.ifft(np.fft.fft(mode)*H)-mode*H[j])))
    checks=dict(direct_Collins_relative=quadrature,free_Gaussian_relative=gaussian,plane_wave_max_abs=plane)
    assert max(quadrature)<1e-10 and gaussian<1e-10 and plane<1e-10,checks
    (R/'analytic_checks.json').write_text(json.dumps(checks,indent=2)); print(checks)

if __name__=='__main__': main()
