"""Retrospective development benchmark. Never point this script at future panels."""
import pandas as pd, numpy as np,json
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from policy import features,screen,mag,score
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'output';out.mkdir(exist_ok=True)
key=['model','index','metric']
def read(name):return pd.read_csv(root/'data'/name,float_precision='round_trip')
def dat(k):
    y=read('labels'+k+'.csv')
    if k!='41':
        e=read('early'+k+'.csv')
        assert len(y)==len(e) and set(e.columns)==set(key+['clean_ce']+[a+str(i) for i in range(4) for a in 'LGH'])
        d=y.merge(e,on=key,validate='1:1')
        assert len(d)==len(y)
        d['P0']=d.L0+.5*d.G0
    else:d=y
    d=d[d.status=='PASS'].copy()
    assert (d.P*d.D!=0).all() and np.isfinite(d[['P','D']]).all().all()
    return d
x,y,z=dat('42'),dat('43'),dat('41')
assert set(x.path)==set(y.path) and set(x.path).isdisjoint(z.path) and set(x.model).isdisjoint(y.model)
ids=np.random.default_rng(20261220).permutation(sorted(x.path.unique()))
train=set(ids[:256])
a=x[x.path.isin(train)];panels={'same11':x[~x.path.isin(train)],'new6':y[~y.path.isin(train)]}
params={'p6':{},'train_images':sorted(train),'status':'DEVELOPMENT_ONLY'}
rows=[];per=[]
def metrics(panel,rule,target,Y,s,keep):
    if Y.sum()==0 or Y.sum()==len(Y):au=ap=None
    else:au=roc_auc_score(Y,s);ap=average_precision_score(Y,s)
    rows.append(dict(panel=panel,rule=rule,target=target,N=len(Y),events=int(Y.sum()),prevalence=Y.mean(),
      AUROC=au,AP=ap,retained=int(keep.sum()),coverage=keep.mean(),risk=float(Y[keep].mean()) if keep.any() else None,
      flagged=int((~keep).sum()),caught=int(Y[~keep].sum())))
def target(d,t):return ((d[t]*d.D)<0).to_numpy()
def mat(d,i):return np.array([features(r,i) for r in d.to_dict('records')])
for t in ['P','P0']:
    for i in [0,1,2,3]:
        f=mat(a,i);ss=StandardScaler().fit(f)
        clf=LogisticRegression(C=1,max_iter=2000).fit(ss.transform(f),target(a,t))
        m=dict(mu=ss.mean_.tolist(),sd=ss.scale_.tolist(),w=clf.coef_[0].tolist(),a=float(clf.intercept_[0]),depth=i)
        m['cut']=float(np.quantile(clf.predict_proba(ss.transform(f))[:,1],.8))
        params['p6'][t+'_D'+str(i)]=m
        for panel,d in panels.items():
            Y=target(d,t);f2=mat(d,i)
            s=np.array([score(v,m) for v in f2]);keep=s<=m['cut']
            assert np.allclose(s,clf.predict_proba(ss.transform(f2))[:,1])
            metrics(panel,'D'+str(i),t,Y,s,keep)
            for model in d.model.unique():
                ix=(d.model==model).values
                per.append(dict(panel=panel,target=t,depth=i,model=model,N=int(ix.sum()),events=int(Y[ix].sum()),coverage=keep[ix].mean(),risk=Y[ix&keep].mean() if (ix&keep).any() else None))
            if i==0:
                for label,base in [('margin',lambda q:-q.P0.abs().to_numpy()),('CE',lambda q:q.clean_ce.to_numpy()),('disagreement',lambda q:((q.L0+.5*q.H0)*q.P0<0).to_numpy().astype(float))]:
                    b=base(d);metrics(panel,label,t,Y,b,b<=np.quantile(base(a),.8))
def qb(d):
    d=d[d.B_accepted].copy()
    assert np.allclose(d.B_D,d.D,rtol=0,atol=1e-10)
    Q=np.array([mag(p)-mag(v) for p,v in zip(d.B_P,d.B_D)])
    assert (d.B_P.abs()>1e-15).all() and (d.B_D.abs()>1e-15).all()
    return Q,(d.P*d.B_P<0).to_numpy()
Q,E=qb(x)
direction=1 if roc_auc_score(E,Q)>.5 else -1
params['qb']={'direction':direction,'cut':float(np.quantile(direction*Q,.95))}
for name,d in [('E2fit',x),('E3replay',z),('E2ext',y)]:
    q,e=qb(d);s=direction*q
    metrics(name,'qB','B_error',e,s,s<params['qb']['cut'])
    k=d[d.B_accepted];assert np.array_equal([screen(p,v,params['qb'])['flag'] for p,v in zip(k.B_P,k.B_D)],s>=params['qb']['cut'])
pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
pd.DataFrame(per).to_csv(out/'per_model.csv',index=False)
(out/'candidate.json').write_text(json.dumps(params,indent=2,allow_nan=False))
print(pd.DataFrame(rows).round(4).to_string(index=False))

