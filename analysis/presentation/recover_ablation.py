"""Independent refit with recovered feature definition and supplied summary references.
No held-out targets used in fitting, feature standardization, or cutoff selection.
Historical implementation and RNG state have not been recovered.
"""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from generate import A, H, load, wrong, pct
from extended import matrix, fit, aurc

V = {
    'D0 (clean point)': list(range(6)),
    'D3 (full)': list(range(21)),
    'D0 + slope': [*range(6),6,7,11,12,16,17],
    'D0 + GGN': [*range(6),8,13,18],
    'D0 + residual': [*range(6),9,10,14,15,19,20],
    'D3 - slope': [i for i in range(21) if i not in (6,7,11,12,16,17)],
    'D3 - GGN': [i for i in range(21) if i not in (8,13,18)],
    'D3 - residual nodes': [i for i in range(21) if i not in (9,10,14,15,19,20)],
    'only t=1/2': [*range(6),*range(16,21)],
    'no t=1/2 (D2)': list(range(16)),
    'no Hessian, 4 nodes': [0,1,2,3,6,7,8,11,12,13,16,17,18],
    'no Hessian, t=0 and 1/2': [0,1,2,3,16,17,18],
    # Margin and both midpoint slope-related features, as defined in the original 21-column matrix.
    'slope t=0 and 1/2': [0,16,17],
}
PANEL = {'E4, 6 new models, 1024 images':'E4_6',
         'E2 extension, 6 models, 256 images outside training':'E2_6',
         'E2, same 11 models, 256 images outside training':'E2_11'}
RULE_PANEL = {'E2-11 (all 512)':'E2_11','E2-ext 6':'E2_6','E4 6':'E4_6'}
RULES = {'tangent L(0)': 'L0','local GGN':'P0','local Hessian':'PH',
         'slope L(1/8)':'L2','slope L(1/4)':'L4','slope L(1/2)':'m1',
         'd(1/2)':'d_half','d50+L/2':'linear_half','d50+L/2+H/8':'quadratic_half'}

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    ds=load(); cand=json.loads((A.parent/'experiments/experiments/DECOUPLING_E4_Progressive_v1/output/candidate.json').read_text())
    imgs=set(cand['train_images']); assert len(imgs)==256
    X={}; E={}; test={}
    for p,d in ds.items():
        if p=='E5': continue
        d=d.sort_values(['model','image_index','calibration']).reset_index(drop=True); d['panel']=p; ds[p]=d
        X[p]=matrix(d); E[p]=wrong(d.P0,d.d)
        test[p]=~d.image_path.isin(imgs).to_numpy() if p.startswith('E2') else np.ones(len(d),bool)
    tr=~test['E2_11']&ds['E2_11'].resolved.to_numpy(); assert tr.sum()==5615
    rows=[]; models={}
    for v,ix in V.items():
        x=X['E2_11'][tr][:,ix]; st,q=fit(x,E['E2_11'][tr]); cut=np.quantile(q.predict_proba(st.transform(x))[:,1],.8)
        models[v]=dict(indices=ix,mu=st.mean_.tolist(),scale=st.scale_.tolist(),weights=q.coef_[0].tolist(),intercept=float(q.intercept_[0]),cutoff=float(cut))
        for p in X:
            e=E[p][test[p]]; s=q.predict_proba(st.transform(X[p][test[p]][:,ix]))[:,1]
            k=s<=cut; j=np.argsort(s,kind='stable')[:int(.8*len(e))]
            rows.append(dict(panel=p,variant=v,features=len(ix),n=len(e),auroc=roc_auc_score(e,s),eaurc=aurc(e,s),kept=int(k.sum()),wrong_kept=int((k&e).sum()),risk_pct=pct(e[k]),errors_at_80=int(e[j].sum()),reversal_error_pct=pct(np.where(s>.5,~e,e))))
    frame=pd.DataFrame(rows); frame.to_csv(out/'ablation_refit.csv',index=False)
    (out/'fitted_parameters.json').write_text(json.dumps(dict(training_n=int(tr.sum()),training_images=len(imgs),models=models),indent=2)+'\n')
    refdir=H/'recovered_ablation/reference'; ref=pd.read_csv(refdir/'ablation_all_panels.csv')
    assert len(ref)==39
    checks=[]
    def check(group,p,v,k,a,b,digits=None):
        # References are printed summaries, not exact binary values.
        ok=abs(float(a)-float(b))<=.5*10**(-digits)+1e-12 if digits is not None else a==b
        checks.append(dict(group=group,panel=p,variant=v,field=k,recomputed=a,reference=b,display_decimals=digits,match=bool(ok)))
    for _,r in ref.iterrows():
        p=PANEL[r['panel']]; v=r['feature set']; z=frame[(frame.panel==p)&(frame.variant==v)].iloc[0]
        m=re.fullmatch(r'(\d+)/(\d+)=([\d.]+)%',r['errors/kept at training cutoff']); assert m
        for k,b,dec in [('features',r.features,None),('auroc',r.AUROC,4),('eaurc',r['E-AURC x1000'],2),('kept',int(m[2]),None),('wrong_kept',int(m[1]),None),('risk_pct',float(m[3]),2),('errors_at_80',r['errors kept at 80% coverage'],None),('reversal_error_pct',r['error after sign flip at risk>0.5 (%)'],2)]:
            check('ablation',p,v,k,z[k],b,dec)
    rr=pd.read_csv(refdir/'rules_all_panels.csv'); rule_rows=[]
    for _,r in rr.iterrows():
        p=RULE_PANEL[r.panel]; d=ds[p]; d=d[d.resolved] if r.rows=='PASS' else d
        g=wrong(d.P0,d.d); col=RULES[r.rule]; v=d.d_half+.5*d.m1 if col=='linear_half' else d[col]
        w=wrong(v,d.d); a=pct(w); delta=100*np.mean(w.astype(int)-g.astype(int))
        for k,x,y,dec in [('n',len(d),r.n,None),('wrong',int(w.sum()),r.wrong,None),('error_pct',a,float(r.err.split()[0]),2),('difference_pp',delta,float(r.vsGGN.split()[0]),2)]:
            check('rules',p,r.rows+' / '+r.rule,k,x,y,dec)
        rule_rows.append(dict(panel=p,rows=r.rows,rule=r.rule,n=len(d),wrong=int(w.sum()),error_pct=a,difference_pp=delta))
    pd.DataFrame(rule_rows).to_csv(out/'rules_refit.csv',index=False)
    checks=pd.DataFrame(checks);checks.to_csv(out/'reference_crosscheck.csv',index=False)
    # Independent paired image-cluster bootstrap for the recovered 3-feature model vs the full selector.
    boot=[]
    for p in ('E4_6','E3_11','E4_11','E2_6','E2_11'):
        e=E[p][test[p]]; x=X[p][test[p]]; d=ds[p][test[p]]; _,ids=np.unique(d.image_index,return_inverse=True);N=ids.max()+1
        W=np.random.default_rng(20261227).multinomial(N,np.full(N,1/N),size=1000)
        draws=[]; ea=[]
        for v in ('slope t=0 and 1/2','D3 (full)'):
            m=models[v]; from scipy.special import expit
            s=expit(m['intercept']+((x[:,m['indices']]-m['mu'])/m['scale'])@m['weights']); ix=np.argsort(s,kind='stable'); eo=e[ix]; io=ids[ix]; ea.append(aurc(e,s)); vals=[]
            for w in W:
                a=np.repeat(eo,w[io]); vals.append(1000*np.mean(np.cumsum(a)/np.arange(1,len(a)+1)))
            draws.append(np.array(vals))
        lo,hi=np.quantile(draws[0]-draws[1],[.025,.975]);boot.append(dict(panel=p,difference=ea[0]-ea[1],low=lo,high=hi,seed=20261227,draws=1000))
    pd.DataFrame(boot).to_csv(out/'three_feature_paired_bootstrap.csv',index=False)
    summary=dict(training_n=int(tr.sum()),variants=len(V),evaluations=len(frame),reference_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(refdir.glob('*.csv'))},checks={k:{'total':int(len(z)),'match':int(z.match.sum())} for k,z in checks.groupby('group')},unmatched=checks[~checks.match].to_dict('records'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2)); print(frame[frame.variant=='slope t=0 and 1/2'].to_string(index=False))
    assert bool(checks.match.all()), 'Reference summary mismatch; inspect reference_crosscheck.csv'
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);main(ap.parse_args().out)
