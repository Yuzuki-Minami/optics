"""Separate high-order free-space effects from material/Jones effects."""
import json,csv
import numpy as np
from physical import R,wave,REF,err
designs=json.loads((R/'designs.json').read_text());rows=[]
for label,band in [('narrow',(488,633)),('visible',(380,780))]:
    for n in [2,4]:
        key=f'{label}_{n}'
        for nm in [band[0],560.5,band[1]]:
            for c in range(3):
                exact,_=wave(designs[key],nm,c);fres,_=wave(designs[key],nm,c,fresnel=True)
                rows.append(dict(design=key,nm=nm,input=c,ASM_error=err(exact,REF[c]),Fresnel_error=err(fres,REF[c]),paired_difference=err(exact,fres)))
with (R/'nonparaxial.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('paired checks',len(rows),'max difference',max(r['paired_difference'] for r in rows))
