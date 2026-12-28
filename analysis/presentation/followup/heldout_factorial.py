"""Replay the primary factorial held-out contrasts from paired CE records.
Input CSV has one row per image, checkpoint and calibration; no image bytes.
The bootstrap reproduces the archived 20,000-draw algorithm and seeds.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

def run(data,out):
    df=pd.read_csv(data,float_precision='round_trip'); results=[]
    for ci,case in enumerate(('axial','axial_ape','mixed','mixed_ape')):
        for mi,metric in enumerate(('raw','centered')):
            a=df[(df.case==case)&(df.metric==metric)].sort_values('image_index')
            assert len(a)==8464 and a.image_index.tolist()==list(range(8464))
            z=(a.full_ce.to_numpy()-a.clean_ce.to_numpy())-(a.s1_ce.to_numpy()-a.clean_ce.to_numpy())
            assert np.isfinite(z).all(); n=len(z); rng=np.random.default_rng(331+ci*100+mi); b=[]
            for off in range(0,20000,64):
                ix=rng.integers(0,n,size=(min(64,20000-off),n),dtype=np.int32); b.extend(z[ix].mean(axis=1))
            lo,hi=np.quantile(b,[.025,.975]); mu=z.mean(); se=z.std(ddof=1)/np.sqrt(n); p=float(2*t.sf(abs(mu/se),n-1)) if se else float(mu==0)
            results.append(dict(case=case,metric=metric,n=n,delta_E=mu,bootstrap_E_low=lo,bootstrap_E_high=hi,p_paired_E=p))
    r=pd.DataFrame(results); p=r.p_paired_E.to_numpy(); ix=np.argsort(p); adj=np.empty_like(p); adj[ix]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[ix]));r['p_Holm_primary_8']=adj;r['significant']=adj<.05;r.to_csv(out,index=False)
    return r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();run(v.data,v.out)
