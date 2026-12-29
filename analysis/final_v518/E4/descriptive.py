"""CPU reconstruction of post hoc descriptive E4 tables. Run in E4/."""
import pandas as pd,numpy as np,json
from pathlib import Path
d=pd.read_csv('E4_verified.csv',float_precision='round_trip')
p=d[d.status=='PASS']
model_order=['vit_small','vit_large','vit_relpos','swin_tiny','rope_axial','rope_mixed']
image_order=[q['path'] for q in json.load(open('E4_candidate_v1.json'))]
rng=np.random.default_rng(20261222)
rows=[]
for name in model_order:
 x=d[d.model.str.startswith(name)].copy()
 assert len(x)==2048
 z=x[x.status=='PASS']
 arr=[]
 for j in ('0','3'):
  a=x[x['keep_P0_D'+j]==1].groupby('image').Y0.agg(['size','sum']).reindex(image_order,fill_value=0)
  arr.append(a.to_numpy())
 a=np.hstack(arr)
 # run the 5000 image draws in chunks for lower memory
 b=np.vstack([a[rng.integers(0,1024,size=(100,1024),dtype=np.int32)].sum(axis=1) for _ in range(50)])
 lo,hi=np.quantile(b[:,1]/b[:,0]-b[:,3]/b[:,2],[.025,.975])
 rows.append(dict(model=x.model.iloc[0],lo=lo,hi=hi,
  median_Lchange=np.median(abs(x.L3-x.L0)/abs(x.P0)),median_Gchange=np.median(abs(x.G3-x.G0)/abs(x.P0)),
  G_change_abs=np.median(abs(x.G3-x.G0)),above10pct=np.sum(abs(z.B_P-z.P)/(abs(z.P)+1e-15)>.1)))
pd.DataFrame(rows).to_csv('descriptive.csv',index=False)
print(pd.DataFrame(rows).round(6).to_string(index=False))
for label,f in p[p.model.str.startswith('rope_mixed')].groupby(lambda j:p.loc[j,'Y']!=p.loc[j,'Y0']):
 print("Mixed-B sign change",label,len(f),np.median(abs(f.G3-f.G0)/abs(f.P0)))
h=pd.read_csv('development/data/labels42.csv',float_precision='round_trip')
for x in (h[(h.status=='PASS') & (h['index']<48)],p):
 u=abs(x.P-x.D);v=abs(x.B_P-x.P)
 print(len(x),sum(u>v),u.median(),v.median())
t=pd.read_csv('timing.csv')
print('Total, REVIEW case hours', t.seconds.sum()/3600,t[t.status=='REVIEW'].seconds.sum()/3600)
for f in ('41','42','43'):
 q=pd.read_csv('development/data/labels'+f+'.csv')
 assert not set(image_order).intersection(q.path)

