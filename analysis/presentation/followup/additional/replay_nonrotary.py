"""Independent paired bootstrap of the eight non-rotary held-out contrasts.
The seed schedule is a new fixed choice, not a claim of historical seed recovery.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
MODELS=('deit','augreg','swin','relpos','moco_base','moco_small','dino_alibi','dino_ape')
def run(data,out):
    results=[]
    with np.load(data,allow_pickle=False) as a:
        assert set(a.files)=={m+'__'+r for m in MODELS for r in ('S1','Full')}
        for i,m in enumerate(MODELS):
            s,f=a[m+'__S1'],a[m+'__Full']; assert s.shape==f.shape==(8464,) and s.dtype==f.dtype==np.float64
            z=f-s; assert np.isfinite(z).all(); n=len(z); mu=z.mean(); se=z.std(ddof=1)/np.sqrt(n)
            rng=np.random.default_rng(331+i); b=[]
            for off in range(0,20000,64):
                ix=rng.integers(0,n,size=(min(64,20000-off),n),dtype=np.int32); b.extend(z[ix].mean(axis=1))
            lo,hi=np.quantile(b,[.025,.975]); p=float(2*t.sf(abs(mu/se),n-1)) if se else float(mu==0)
            results.append(dict(model=m,n=n,delta_E=mu,bootstrap_E_low=lo,bootstrap_E_high=hi,p_paired_E=p))
    r=pd.DataFrame(results);p=r.p_paired_E.to_numpy();ix=np.argsort(p); adj=np.empty_like(p);adj[ix]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[ix]));r['p_Holm_8']=adj;r['significant']=adj<.05;r.to_csv(out,index=False);return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();print(run(v.data,v.out).to_string(index=False))
