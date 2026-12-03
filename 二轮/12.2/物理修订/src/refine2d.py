"""Additional 2D sampling check on the largest coarse/fine discrepancy per design."""
import csv,json
import numpy as np
from two_dimensional import run2,target
from physical import R,err
rows=list(csv.DictReader((R/'2d.csv').open())); designs=json.loads((R/'designs.json').read_text());out=[]
for key in ['narrow_2','narrow_4','visible_2','visible_4']:
    worst=max((r for r in rows if r['design']==key),key=lambda r:float(r['grid_difference']))
    nm=float(worst['nm']);c=int(worst['input'])
    fine,_=run2(designs[key],nm,c,2048);finer,eta=run2(designs[key],nm,c,4096)
    row=dict(design=key,nm=nm,input=c,error=err(finer,target(c)),refinement=err(fine,finer),throughput=eta)
    out.append(row);print(row,flush=True)
    (R/'2d_refinement.json').write_text(json.dumps(out,indent=2))
