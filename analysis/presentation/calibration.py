"""Paired calibration diagnostics and norms of the preserved original positional vectors."""
import argparse, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from generate import H, A, csv, wrong

def main(out):
    out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for panel in ('E2_11','E3_11','E4_11','E2_6','E4_6'):
        d=csv(A/('e4/data/'+panel+'.csv.gz' if panel.startswith('E4') else 'e2_e3_e6/data/positional/'+panel+'.csv'))
        z=d[d.resolved].pivot(index=['model','image_index'],columns='calibration',values=['P','d']).dropna()
        p0,p1=z['P']['raw'],z['P']['centered'];d0,d1=z['d']['raw'],z['d']['centered'];p=(np.sign(p0)!=np.sign(p1));q=(np.sign(d0)!=np.sign(d1));r=wrong(p0,d0);c=wrong(p1,d1);v=r!=c
        ids=z.index.get_level_values('image_index').to_numpy(int);n=d.image_index.nunique();W=np.random.default_rng(20261227).multinomial(n,np.full(n,1/n),size=10000);bs=100*(W@np.bincount(ids,weights=v,minlength=n))/(W@np.bincount(ids,minlength=n));low,high=np.quantile(bs,[.025,.975]);rows.append(dict(panel=panel,pairs=len(z),changed=int(v.sum()),percent=100*v.mean(),ci_low=low,ci_high=high,P_only=int((p&~q).sum()),d_only=int((q&~p).sum()),both=int((p&q).sum()),raw_only=int((r&~c).sum()),centered_only=int((c&~r).sum())))
    pd.DataFrame(rows).to_csv(out/'calibration_changes.csv',index=False)
    import torch
    torch.set_num_threads(1)
    rows=[]
    repo=A.parent;reg=csv(repo/'registry/perturbation_registry.csv');reg=reg[reg.panel.isin(['e211','e26','e46'])];assert len(reg)==92
    for r in reg.itertuples():
        p=repo/'inputs/positional'/r.panel/r.model/(r.role+'.pt');assert hashlib.sha256(p.read_bytes()).hexdigest()==r.tensor_file_sha256
        v=torch.load(p,map_location='cpu',weights_only=True);v=v['vector'] if isinstance(v,dict) else v
        assert torch.is_tensor(v) and torch.isfinite(v).all()
        rows.append(dict(panel=r.panel,model=r.model,role=r.role,n=v.numel(),dtype=str(v.dtype),norm=float(v.double().norm()),sha256=r.tensor_file_sha256))
    pd.DataFrame(rows).to_csv(out/'positional_vector_norms.csv',index=False)
    print('CALIBRATION AND NORMS',len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);main(p.parse_args().out)
