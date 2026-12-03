"""Independent physical consistency tests; save evidence instead of only assertions."""
import json
import numpy as np
from physical import *

def main():
    rng=np.random.default_rng(97); u=rng.normal(size=(2,101))+1j*rng.normal(size=(2,101)); phase=rng.normal(size=101)
    unitary=max(float(np.max(abs(np.sum(abs(jones(u,phase,d))**2,axis=0)-np.sum(abs(u)**2,axis=0)))) for d in [.2,1.3,np.pi,4.8])
    e=np.array([np.ones(101),np.zeros(101)]); out=jones(e,phase,np.pi)
    ideal_pb=float(np.max(abs(out[1]-1j*np.exp(1j*phase))))
    # Direct integration of input against the Fourier kernel, independent of Gaussian formula.
    x=np.linspace(-.001,.001,20001); xx=XP.ravel()[::17]
    digital=[]
    for c in range(3):
        amp=np.trapezoid(input_field(x,c,True)[None,:]*np.exp(-2j*np.pi*xx[:,None]*x/K),x,axis=1)/np.sqrt(K)
        digital.append(err(abs(amp)**2,density(xx,c).ravel()))
    # Check half-wave, aperture-free limit through a modest finite-aperture design.
    design=dict(a=[10,0],b=[-10,10],gaps=[.1,.1]);nm=560.5
    ref=pixels(1,*((lambda m:(nm*1e-9*m[1],m[0]))(mat(design['a'],design['b'],design['gaps'],nm))))
    p,_=wave(design,nm,1,'glass',fresnel=True)
    agreement=err(p,ref.ravel())
    # Fixed physical detector integration, quadrature refinement independent of FFT mesh.
    q,w=np.polynomial.legendre.leggauss(12)
    xp=(EDGES[:-1,None]+EDGES[1:,None])/2+np.diff(EDGES)[:,None]*q/2
    quad=[]
    for c in range(3):
        fine=(density(xp,c).reshape(128,12)*np.diff(EDGES)[:,None]*w/2).sum(-1)
        quad.append(err(fine,REF[c]))
    checks=dict(jones_unitarity=unitary,half_wave_conversion=ideal_pb,direct_Fourier=digital,pixel_quadrature=quad,Fresnel_ABCD_pixels=agreement,n_BK7_587_6=float(glass(587.6)),retardance_assumption='delta=pi*lambda0/lambda; constant birefringence scenario, not a fitted LC material')
    assert unitary<1e-12 and ideal_pb<1e-12 and max(digital)<1e-10 and max(quad)<1e-6 and agreement<1e-4,checks
    (R/'verification.json').write_text(json.dumps(checks,indent=2));print(checks)

if __name__=='__main__':main()
