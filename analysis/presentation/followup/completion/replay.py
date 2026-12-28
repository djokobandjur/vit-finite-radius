"""Replay rotary paired held-out contrasts and development loss differences.
The bootstrap uses a single newly specified RNG stream with the recorded seed.
No claim of historical random-stream equivalence is made.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

def run(here):
    results=[]; rng=np.random.default_rng(331)
    with np.load(here/'rotary_E.npz',allow_pickle=False) as a:
        assert np.array_equal(a['swin_mixed_tiny__indices'],a['deit_axial_small__indices'])
        assert len(np.unique(a['swin_mixed_tiny__indices']))==8464
        for model,nfull in [('swin_mixed_tiny',5),('deit_axial_small',1)]:
            for cal in ('raw','centered'):
                for i in range(nfull):
                    s=a[f'{model}__S1_{cal}']; f=a[f'{model}__Full{i}_{cal}']; clean=a[f'{model}__clean']
                    assert s.shape==f.shape==clean.shape==(8464,)
                    z=(f-clean)-(s-clean); assert np.isfinite(z).all(); n=len(z); mu=z.mean(); se=z.std(ddof=1)/np.sqrt(n)
                    b=[]
                    for off in range(0,20000,64):
                        ix=rng.integers(0,n,size=(min(64,20000-off),n),dtype=np.int32);b.extend(z[ix].mean(axis=1))
                    lo,hi=np.quantile(b,[.025,.975]);p=float(2*t.sf(abs(mu/se),n-1))
                    results.append(dict(model=model,calibration=cal,full=i,n=n,delta_E=mu,bootstrap_E_low=lo,bootstrap_E_high=hi,p_paired_E=p))
    r=pd.DataFrame(results);p=r.p_paired_E.to_numpy();ix=np.argsort(p);adj=np.empty_like(p);adj[ix]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[ix]));r['p_Holm_12']=adj;r['significant']=adj<.05;r.to_csv(here/'rotary_results.csv',index=False)
    a=pd.read_csv(here/'development_endpoints.csv',float_precision='round_trip');n=pd.read_csv(here/'../../results/positional_vector_norms.csv' if (here/'../../results/positional_vector_norms.csv').exists() else here/'norms.csv',float_precision='round_trip');k=['panel','model','role'];assert len(a)==80 and len(n)==92 and not a.duplicated(k).any() and not n.duplicated(k).any()
    a['damage_ce']=a.perturbed_ce-a.clean_ce; z=n.merge(a,on=k,how='left',validate='one_to_one');z['damage_milli_ce']=1000*z.damage_ce;z['development_endpoint_available']=z.damage_ce.notna();assert z.development_endpoint_available.sum()==80;z.to_csv(here/'development_results.csv',index=False)
    return r,z
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();r,z=run(a.data);print(r.to_string(index=False));print('development endpoints',z.development_endpoint_available.sum())
