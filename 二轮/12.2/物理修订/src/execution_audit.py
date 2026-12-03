"""Audit saved executable results, produce a verifiable run inventory."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from physical import ROOT,R

def main():
    files=[]
    for p in sorted((ROOT/'src').glob('*.py')):
        compile(p.read_text(encoding='utf-8'),str(p),'exec')
        files.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    waves=list(csv.DictReader((R/'wave.csv').open()));assert len(waves)==648
    archive=np.load(R/'outputs.npz')
    assert all(np.isfinite(archive[k]).all() for k in archive.files)
    old=list(csv.DictReader((R/'previous_p_audit.csv').open()));assert len(old)==42
    refined=[]
    for p in sorted(R.glob('converged_*.json')):
        rec=json.loads(p.read_text());arc=np.load(p.with_suffix('.npz'))
        assert arc['pixels'].shape==(64,64) and np.isfinite(arc['pixels']).all()
        refined.append({k:rec[k] for k in ['design','N','span','nm','input','error','seconds']})
    result=dict(one_dimensional_scores=len(waves),previous_surfaces_audited=len(old),saved_1d_arrays=len(archive.files),analytic_checks=json.loads((R/'verification.json').read_text()),completed_fine_2d_runs=refined,source_hashes=files)
    (R/'execution_inventory.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
