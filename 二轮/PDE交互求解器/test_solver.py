import unittest
import numpy as np
from solver import *

class Checks(unittest.TestCase):
    def test_2d_exact_plane_wave(self):
        n=128;span=.008;nm=580.5;lam=nm*1e-9;z=.13
        x=(np.arange(n)-n//2)*span/n;fx=7/span;fy=5/span
        u=np.exp(2j*np.pi*(fx*x[None,:]+fy*x[:,None]))
        d=dict(a_per_m=[0.],b_per_m=[0.],gaps_m=[z])
        out,diag=core.propagate_field_2d(d,nm,u,span)
        v=lam**2*(fx*fx+fy*fy)
        factor=np.exp(-2j*np.pi*z/lam*v/(1+np.sqrt(1-v)))
        np.testing.assert_allclose(out,u*factor,atol=1e-11)
        self.assertAlmostEqual(diag['power_ratio'],1.,places=12)

    def test_2d_fresnel_agrees_with_separable_1d(self):
        n=512;span=.008;x=(np.arange(n)-n//2)*span/n
        a=np.exp(-(x/.0003)**2+1200j*x)
        b=np.exp(-((x-.0001)/.0004)**2-800j*x)
        out,_=core.propagate_field_2d(DESIGN,560.5,b[:,None]*a[None,:],span,exact=False)
        aa,_=core.propagate_field(DESIGN,560.5,a,span,exact=False)
        bb,_=core.propagate_field(DESIGN,560.5,b,span,exact=False)
        self.assertLess(rel(out,bb[:,None]*aa[None,:]),1e-11)

    def test_2d_nonseparable_initial_and_wave_channels(self):
        p=dict(backend='ASM',n=64,asm_n2=512,asm_span_mm=8.,
               initial='exp(-(x**2+y**2+0.4*x*y))',kind='波动方程',velocity='0.3j*exp(-((x-1)**2+(y+0.5)**2))')
        r=solve(p);a=solve(dict(p,velocity='0'));b=solve(dict(p,initial='0'))
        np.testing.assert_allclose(r['output'],a['output']+b['output'],atol=1e-12)
        preview=solve(dict(p,backend='ABCD'))
        self.assertLess(rel(r['output'],preview['output']),.001)

    def test_heat_analytic_2d(self):
        r=solve({});x,y=np.meshgrid(r['x'],r['x'])
        exact=np.exp(-(x*x+y*y)/2)/2
        self.assertLess(rel(r['reference'],exact),1e-8)
        self.assertLess(r['metrics']['complex_relative'],.001)
        self.assertGreater(r['metrics']['raw_complex_relative'],1)

    def test_wave_zero_mode_and_velocity(self):
        r=solve(dict(kind='波动方程',initial='2',velocity='3',t=.7,n=64))
        np.testing.assert_allclose(r['reference'],4.1,atol=1e-12)
        r=solve(dict(kind='波动方程',initial='0',velocity='cos(2*pi*x/12)',t=.7,n=64))
        x,y=np.meshgrid(r['x'],r['x']);w=2*np.pi/12
        np.testing.assert_allclose(r['reference'],np.cos(w*x)*np.sin(w*.7)/w,atol=1e-12)

    def test_schrodinger_and_advection_modes(self):
        for kind in ['Schrödinger','平流','Airy（x方向）']:
            r=solve(dict(dim=1,kind=kind,exponent=PRESETS[kind],initial='exp(1j*2*pi*x/12)',n=64))
            k=2*np.pi/12
            e={'Schrödinger':-1j*.5*k*k/2,'平流':-1j*.5*k,'Airy（x方向）':1j*.5*k**3}[kind]
            np.testing.assert_allclose(r['reference'],r['initial']*np.exp(e),atol=1e-12)

    def test_czt_against_direct_collins_quadrature(self):
        rng=np.random.default_rng(8);u=rng.normal(size=(64,64))+1j*rng.normal(size=(64,64))
        x=(np.arange(64)-32)*.0036/64;f=np.fft.fftshift(np.fft.fftfreq(64,.0036/64))
        raw,fixed,d,phase=lct_spectrum(u,x,f,488.)
        s=488e-9*d['B'];M=np.exp(-2j*np.pi*np.outer(core.K*f/s,x))*np.exp(1j*np.pi*d['A']*x*x/s)[None,:]
        expected=(core.K/s)*(M@u@M.T)
        self.assertLess(rel(fixed,expected),1e-10)

    def test_old_wave_regression(self):
        # Independent literal archived propagation, before arbitrary-field extraction.
        n=32768;span=.032;nm=488.;x=(np.arange(n)-n//2)*span/n;dx=span/n;lam=nm*1e-9
        f=np.fft.fftfreq(n,dx);v=(lam*f)**2
        u=core.encoded(x,'coherent')*np.exp(1j*np.pi*core.GAMMA*x*x)*np.exp(-1j*np.pi*core.GAMMA*x*x)
        for a,b,z in zip(DESIGN['a_per_m'],DESIGN['b_per_m'],DESIGN['gaps_m']):
            u*=np.exp(-1j*np.pi*(a+b*nm/560.5)*x*x/lam)
            phase=-2*np.pi*z/lam*v/(1+np.sqrt((1-v).astype(complex)))
            u=np.fft.ifft(np.fft.fft(u)*np.exp(1j*phase))
        I=abs(u)**2;cum=np.r_[0,np.cumsum((I[:-1]+I[1:])*.5*dx)]
        expected=np.diff(np.interp(core.ED,x,cum))
        actual,_=core.wave(DESIGN,nm,'coherent')
        np.testing.assert_array_equal(actual,expected)

    def test_asm_matches_preview_for_smooth_input(self):
        a=solve(dict(dim=1,backend='ASM'));b=solve(dict(dim=1,backend='ABCD'))
        self.assertLess(rel(a['output'],b['output']),1e-4)

    def test_zero_and_rejected_expressions(self):
        r=solve(dict(initial='0'));self.assertIsNone(r['metrics']['complex_relative'])
        for expr in ["__import__('os')",'x.__class__','[x for x in x]','2**(2**16)','exp(1000)']:
            with self.assertRaises((ValueError,FloatingPointError)):expression(expr,dict(x=np.arange(3)),(3,))
        with self.assertRaises(ValueError):solve(dict(exponent='100*t*k2'))

if __name__=='__main__':unittest.main()
