#!/usr/bin/env python3
"""Independent image-cluster bootstrap, fixed seed; not the original locked script."""
import argparse,json,pathlib
import numpy as np
import pandas as pd

def analyze(p,seed=20261227,B=10000):
    a=pd.read_csv(p); assert not a.duplicated(['model','image_index','calibration']).any()
    d=a.d.to_numpy();m1=a.m1.to_numpy();m2=a.m2.to_numpy();p0=a.P0.to_numpy();kept=a.check.to_numpy();err1=m1*d<=0;err2=m2*d<=0;err0=p0*d<=0
    # Fixed observed margin-matched subset; do not refit selection on bootstrap samples.
    order=np.argsort(-abs(m1),kind='stable'); margin=np.zeros(len(a),bool);margin[order[:kept.sum()]]=True
    s=pd.DataFrame(dict(i=a.image_index,n=1,err0=err0,err1=err1,err2=err2,k=kept,w=kept&err1,margin=margin,mw=margin&err1))
    g=s.groupby('i').sum().to_numpy(dtype=float);assert len(g)==1024
    rng=np.random.default_rng(seed);chunks=[]
    for j in range(0,B,200):
        idx=rng.integers(0,1024,(min(200,B-j),1024)); chunks.append(g[idx].sum(axis=1))
    boot=np.concatenate(chunks)
    def f(v):
        n,e0,e1,e2,k,w,m,mw=v.T
        return np.stack([100*k/n,100*w/k,100*(w/k-mw/m),100*(e2-e1)/n,100*(e1-e0)/n],axis=-1)
    obs=f(g.sum(axis=0));b=f(boot)
    names=['coverage','selective_error','check_minus_fixed_margin','two_minus_one','one_minus_local']
    out={k:{'value':float(obs[i]),'CI95':np.quantile(b[:,i],[.025,.975]).tolist(),'upper95_one_sided':float(np.quantile(b[:,i],.95))} for i,k in enumerate(names)}
    return dict(seed=seed,resamples=B,margin='fixed observed top-|m1| mask; not reranked per resample',results=out)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('csv',type=pathlib.Path);ap.add_argument('out',type=pathlib.Path);a=ap.parse_args();a.out.write_text(json.dumps(analyze(a.csv),indent=2)+'\n');print(a.out.read_text())
