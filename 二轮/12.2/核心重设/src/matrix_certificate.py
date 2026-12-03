"""Coefficient recurrence and interval stationary points for the actual prescription."""
import json
import numpy as np
from numpy.polynomial import Polynomial as P
from core import R,B0,matrix
d=json.loads((R/'prescriptions.json').read_text())['positive6']
A,B,C,D=P([1]),P([0]),P([0]),P([1])
for a,b,z in zip(d['a_per_m'],d['b_per_m'],d['gaps_m']):
    p=P([a,b]);C,D=C-p*A,D-p*B;A,B=A+z*C,B+z*D
res=P([0,1])*B/B0-1
records=[]
for lo,hi in [(488,633),(380,780)]:
    ends=[lo/560.5,hi/560.5]
    roots=res.deriv().roots();points=ends+[float(z.real) for z in roots if abs(z.imag)<1e-7 and ends[0]<z.real<ends[1]]
    vals=abs(res(points));j=int(np.argmax(vals))
    records.append(dict(band_nm=[lo,hi],scale_max=float(vals[j]),worst_nm=points[j]*560.5,stationary_points_nm=[x*560.5 for x in points]))
det=A*D-B*C-P([1]);test=np.linspace(380/560.5,780/560.5,31)
numeric=matrix(d,test*560.5)
assert max(abs(A(test)-numeric[0]))<1e-8
assert max(abs(B(test)-numeric[1]))<1e-8
out=dict(A_coefficients=A.coef.tolist(),B_m_coefficients=B.coef.tolist(),C_per_m_coefficients=C.coef.tolist(),D_coefficients=D.coef.tolist(),determinant_coefficient_residual=float(max(abs(det.coef))),intervals=records,certificate_type='floating-point polynomial stationary point calculation, not interval-arithmetic proof')
(R/'matrix_coefficients.json').write_text(json.dumps(out,indent=2));print(records)
