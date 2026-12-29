import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
d=pd.read_csv('E4_verified.csv',float_precision='round_trip').sort_values(['image','model','metric'])
p=d[d.status=='PASS']; assert len(p)==12111 and len(d)==12288
stat=[];report=[];aux=[];ci=[]
def evaluate(x,sub,target):
 y=x['Y0' if target=='P0' else 'Y'].values
 n=len(y);k=int(.8*n)
 scores={f'D{i}':x[f'{target}_D{i}'].values for i in range(4)}
 scores.update(clean=x.clean_ce.values,margin=-abs(x.P0.values))
 if target=='P0':
  for name in ['CE25','CE50']:
   scores[name+'_aligned']=(-np.sign(x.P0)*x[name]).values
   scores[name+'_aligned_ratio']=(-x[name]/x.P0).values
 for m,s in scores.items():
  order=np.argsort(s,kind='stable')
  row=dict(group=sub,target=target,method=m,N=n,events=y.sum(),prevalence=y.mean(),n80=k,e80=y[order[:k]].sum(),risk80=y[order[:k]].mean(),AUROC=roc_auc_score(y,s),AP=average_precision_score(y,s))
  if m.startswith('D'):
   keep=x['keep_'+target+'_'+m].values.astype(bool)
   row.update(retained=keep.sum(),coverage=keep.mean(),wrong=y[keep].sum(),risk=y[keep].mean() if keep.any() else np.nan)
  stat.append(row)
for name,x in [('PASS',p),('All_endpoint',d),('no_mixed',p[~p.model.str.startswith('rope_mixed')]),*p.groupby('model'),*p.groupby('metric')]:
 for target in (['P0'] if name=='All_endpoint' else ['P0','P']):evaluate(x,name,target)
 b=x[x.accept==1]
 if name!='All_endpoint':
  report.append(dict(group=name,N=len(x),accepted=len(b),wrong=int(b.err.sum()),flagged=int(b.flag.sum()),burden=b.flag.mean(),caught=int((b.err*b.flag).sum()),corrected=((x.Y0==1)&(x.Y==0)).sum(),introduced=((x.Y0==0)&(x.Y==1)).sum(),both_wrong=((x.Y0==1)&(x.Y==1)).sum()))
 aux.append(dict(group=name,**{m:np.mean(v*x.D<0) for m,v in dict(gradient=x.L0,GGN=x.P0,Hessian=x.L0+x.H0/2,CE25=x.CE25,CE50=x.CE50,extrapolate=6*x.CE50-8*x.CE25).items()}))
pd.DataFrame(stat).to_csv('summary.csv',index=False)
pd.DataFrame(report).to_csv('diagnostic.csv',index=False)
pd.DataFrame(aux).to_csv('exploratory.csv',index=False)
print(pd.DataFrame(stat).query('group=="PASS" or (method in ["D0","D3"] and target=="P0")').round(5).to_string(index=False),flush=True)
def bootstrap(x,target,group):
 y=x['Y0' if target=='P0' else 'Y'].values
 ids=pd.factorize(x.image)[0];n=ids.max()+1
 rng=np.random.default_rng(20261221)
 ords=[np.argsort(x[target+'_D'+i].values,kind='stable') for i in ('0','3')]
 out=[]
 for r in range(100):
  w=rng.multinomial(n,np.full(n,1/n),size=100).astype(np.int32)
  vals=[]
  for order in ords:
   a=w[:,ids[order]]
   c=np.cumsum(a,axis=1,dtype=np.int32)
   k=(c[:,-1]*4)//5
   a=np.clip(k[:,None]-c+a,0,a)
   vals.append((a@y[order])/k)
  out.extend(vals[1]-vals[0])
 lo,hi=np.quantile(out,[.0125,.9875]); k=len(x)*4//5
 ci.append(dict(group=group,target=target,diff=y[ords[1][:k]].mean()-y[ords[0][:k]].mean(),lower=lo,upper=hi))
 print(ci[-1],flush=True)
bootstrap(p,'P0','PASS')
bootstrap(p,'P','PASS')
bootstrap(d,'P0','All_endpoint')
pd.DataFrame(ci).to_csv('bootstrap.csv',index=False)
