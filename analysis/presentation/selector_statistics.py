"""Frozen-selector confidence intervals, integrated predictor selectors and overlap diagnostics.
All models fixed; independent paired image-bootstrap draws.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from generate import A,load,pct,wrong
from extended import matrix,aurc
SEED=20261227

def main(out):
    out.mkdir(parents=True,exist_ok=True); ds=load();cand=json.loads((A.parent/'experiments/experiments/DECOUPLING_E4_Progressive_v1/output/candidate.json').read_text());rows=[];contrasts=[];overlaps=[]
    for p in ('E4_6','E3_11','E4_11'):
        d=ds[p].sort_values(['model','image_index','calibration']).reset_index(drop=True);d['panel']=p;x=matrix(d);N=d.image_index.nunique();ids=d.image_index.to_numpy();W=np.random.default_rng(SEED).multinomial(N,np.full(N,1/N),size=10000).astype(float)
        def b(v):return W@np.bincount(ids,weights=np.asarray(v,float),minlength=N)
        def rate(w,k):return 100*b(w&k)/b(k)
        e=wrong(d.P0,d.d);es={};scores={};keep={};rates={};n80=int(.8*len(d))
        for n in ('P0_D0','P0_D1','P0_D2','P0_D3'):
            z=cand['p6'][n];s=expit(z['a']+((x[:,:len(z['w'])]-np.array(z['mu']))/np.array(z['sd']))@np.array(z['w']));scores[n]=s;keep[n]=s<=z['cut']
        scores['Agreement with slope']=-d.m1.to_numpy()/d.P0.to_numpy();keep['Agreement with slope']=d.P0.to_numpy()*d.m1.to_numpy()>0
        for n,k in keep.items():
            rates[n]=rate(e,k);lo,hi=np.quantile(rates[n],[.025,.975]);j=np.argsort(scores[n],kind='stable')[:n80];es[n]=int(e[j].sum());rows.append(dict(panel=p,selector=n,n=len(d),kept=int(k.sum()),coverage=pct(k),wrong=int((e&k).sum()),risk=pct(e[k]),low=lo,high=hi,errors_at_80=es[n],eaurc=aurc(e,scores[n])))
        k0,k3=keep['P0_D0'],keep['P0_D3'];
        for name,k in [('both',k0&k3),('clean only',k0&~k3),('all positions only',~k0&k3),('neither',~k0&~k3)]:overlaps.append(dict(panel=p,partition=name,kept=int(k.sum()),wrong=int((e&k).sum())))
        diff=rates['P0_D3']-rates['P0_D0'];level=.975 if p=='E4_6' else .95;lo,hi=np.quantile(diff,[(1-level)/2,(1+level)/2]);contrasts.append(dict(panel=p,contrast='frozen risk all minus clean',estimate=pct(e[k3])-pct(e[k0]),low=lo,high=hi,level=level))
        # Fixed-rank masks for pooled 80% contrast; resample images jointly.
        masks=[]
        for n in ('P0_D0','P0_D3'):
            k=np.zeros(len(d),bool);k[np.argsort(scores[n],kind='stable')[:n80]]=True;masks.append(k)
        k0,k3=masks; diff=rate(e,k3)-rate(e,k0);lo,hi=np.quantile(diff,[.025,.975]);contrasts.append(dict(panel=p,contrast='fixed pooled 80% masks all minus clean',estimate=pct(e[k3])-pct(e[k0]),low=lo,high=hi,level=.95))
        if p=='E3_11':
            slope=wrong(d.m1,d.d);rev=np.where(scores['P0_D3']>.5,~e,e);v=100*b(rev.astype(int)-slope.astype(int))/b(np.ones(len(d)));lo,hi=np.quantile(v,[.025,.975]);contrasts.append(dict(panel=p,contrast='all-position reversal minus slope',estimate=pct(rev)-pct(slope),low=lo,high=hi,level=.95))
        if p=='E4_6':
            g=d[d.resolved].copy(); xx=x[d.resolved]; er=wrong(g.P,g.d);scores2={};masks2=[];n=int(.8*len(g));assert len(g)==12111
            for k in ('P_D0','P_D1','P_D2','P_D3'):
                z=cand['p6'][k];s=expit(z['a']+((xx[:,:len(z['w'])]-np.array(z['mu']))/np.array(z['sd']))@np.array(z['w']));sel=s<=z['cut'];j=np.argsort(s,kind='stable')[:n];mask=np.zeros(len(g),bool);mask[j]=True;masks2.append(mask);scores2[k]=dict(selector=k,n=len(g),kept=int(sel.sum()),wrong=int((sel&er).sum()),risk=pct(er[sel]),errors_at_80=int(er[j].sum()),eaurc=aurc(er,s))
            pd.DataFrame(scores2.values()).to_csv(out/'integrated_selector_operating_points.csv',index=False)
            def br(v):return W@np.bincount(g.image_index,weights=v,minlength=N)
            a,b0=masks2[0],masks2[-1];delta=100*(br(er&b0)/br(b0)-br(er&a)/br(a));lo,hi=np.quantile(delta,[.0125,.9875]);contrasts.append(dict(panel=p,contrast='integrated frozen 80% masks all minus clean',estimate=pct(er[b0])-pct(er[a]),low=lo,high=hi,level=.975))
        print('SELECTOR',p,flush=True)
    for name,r in [('selector_intervals',rows),('selector_contrasts',contrasts),('selector_overlap',overlaps)]:pd.DataFrame(r).to_csv(out/(name+'.csv'),index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);main(p.parse_args().out)
