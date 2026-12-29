"""Run from E4. Build the exact full-endpoint and PASS tables and the chart."""
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json,hashlib
import sys
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
d=pd.read_csv('E4_verified.csv',float_precision='round_trip').sort_values(['image','model','metric'])
assert len(d)==12288 and d.image.nunique()==1024
assert not d.duplicated(['image','model','metric']).any()
p=d[d.status=='PASS']
assert len(p)==12111
assert np.array_equal(d.Y0,d.P0*d.D<0)
assert np.array_equal(p.Y,p.P*p.D<0)
# Additional fixed-policy comparisons. All metrics in proportions.
out=[]; perf=[]
for x,target,y in [(d,'P0','Y0'),(p,'P','Y')]:
 for scope,g in [('All',x),*x.groupby('model')]:
  row=dict(scope=scope,target=target,n=len(g),errors=g[y].sum())
  for j in range(4):
   name=target+'_D'+str(j)
   sub=g[g['keep_'+name]==1]
   row.update({name+'_n':len(sub),name+'_wrong':sub[y].sum(),name+'_score':sub[name].mean(),name+'_at80':g.nsmallest(len(g)*4//5,name)[y].sum()})
  perf.append(row)
 for a in [0,1]:
  for b in [0,1]:
   u=x[(x['keep_'+target+'_D0']==a)&(x['keep_'+target+'_D3']==b)]
   out.append(dict(target=target,D0=a,D3=b,n=len(u),events=u[y].sum()))
pd.DataFrame(out).to_csv('transitions.csv',index=False)
pd.DataFrame(perf).to_csv('by_model.csv',index=False)
w=np.random.default_rng(20261221).multinomial(1024,np.full(1024,1/1024),size=10000).astype(float)
ci=[]
for x,key,y in [(d,'P0','Y0'),(p,'P','Y')]:
 r=[]
 for j in [0,3]:
  s=x[x['keep_'+key+'_D'+str(j)]==1].groupby('image')[y].agg(['sum','size']).reindex(sorted(d.image.unique()),fill_value=0)
  totals=w@s.to_numpy(); r.append(totals[:,0]/totals[:,1])
 lo,hi=np.quantile(r[1]-r[0],[.0125,.9875])
 ci.append(dict(target=key,low=lo,high=hi))
print(ci,out)
pd.DataFrame(ci).to_csv('fixed_ci.csv',index=False)
fig,aa=plt.subplots(1,2,figsize=(7.12,2.65))
fig.subplots_adjust(left=.075,bottom=.2,right=.982,top=.835,wspace=.26)
for i,(ax,groups,title) in enumerate(zip(aa,[[d],[z for _,z in d.groupby('model')]],['(a)  One cutoff across models','(b)  Equal coverage per model'])):
 frac=np.arange(500,1001)/1000
 ns=[np.floor(frac*len(z)).astype(int) for z in groups]
 N=np.sum(ns,axis=0)
 floor=np.sum([np.maximum(0,n-len(z)+z.Y0.sum()) for n,z in zip(ns,groups)],axis=0)*100/N
 ax.fill_between(frac*100,0,floor,color='#d9dce0',linewidth=0)
 ax.plot(frac*100,floor,color='#656872',lw=1,ls='--',label='Floor')
 for j,col in enumerate(['#a14026','#b68111','#3975ac','#00685e']):
  k='P0_D'+str(j)
  err=np.sum([z.sort_values(k).Y0.to_numpy().cumsum()[n-1] for n,z in zip(ns,groups)],axis=0)
  ax.plot(frac*100,100*err/N,color=col,lw=1.65,ls=['-','--',':','-'][j],label='D'+str(j))
  ax.scatter(80,100*err[300]/N[300],color=col,s=13,edgecolor='white',linewidths=.4,zorder=6)
 ax.set_xlim(50,100);ax.set_ylim(-.2,14);ax.set_xticks([50,60,70,80,90,100]);ax.set_yticks([0,3,6,9,12])
 ax.set_title(title,loc='left',fontsize=9.7,weight='bold');ax.set_xlabel('Coverage (%)')
 ax.axvline(80,color='#777777',lw=.6,ls='--',zorder=0)
 ax.grid(axis='y',lw=.4,color='#c6cdd1');ax.set_axisbelow(True)
 if not i:ax.set_ylabel('Selective risk (%)');ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=8,columnspacing=1,handlelength=2)
fig.savefig('../figures/e4.pdf')
if len(sys.argv)>1:
 root=Path(sys.argv[1]); meta=[];times=[]
 for f in sorted(root.glob('*Progressive*v1_results/*/E4/frozen.json')):
  m=f.parent.parent.name; pins=json.loads(f.read_bytes())['models'][m]
  match=next(t for t in root.glob('*/slot*/identity.json') if hashlib.sha256(t.read_bytes()).hexdigest()==pins['identity'])
  ident=json.loads(match.read_bytes())
  meta.append(dict(model=m,checkpoint=ident['checkpoint'],dimension=ident['dimension'],**pins))
  for g in f.parent.glob('*/*/result.json'):
   rec=json.loads(g.read_bytes()); times.append(dict(model=m,index=rec['index'],metric=rec['metric'],status=rec['status'],seconds=rec['seconds']))
 pd.DataFrame(meta).to_csv('registry.csv',index=False)
 t=pd.DataFrame(times);assert len(t)==len(d)
 t.to_csv('timing.csv',index=False)
 print(t.groupby('status').seconds.agg(['size','sum','median']))

