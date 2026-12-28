from core import *
import numpy as np
from scipy.stats import binomtest
import sys
stage=sys.argv[1]; n=1024 if stage=='main' else 2
models=read(HERE/'spec.json')['main_models']; rng=np.random.default_rng(331)
out={}
for group in ('qkv','mlp'):
 for method in ('m1','m2'):
  a=np.full((len(models),n,4),np.nan)
  for j,m in enumerate(models):
   for i in range(n):
    row=read(HERE/'results'/stage/f'{m}_{group}'/f'{i:04d}.json')
    for k,key in enumerate(('layer_S1','layer_Full','output_S1','output_Full')):
     r=row['rays'][key];ref=np.array(r['values']['reference']);den=np.abs(ref).sum()
     if r['history'][-1]['ok'] and den>1e-15:
      a[j,i,k]=(np.abs(np.array(r['values'][method])-ref).sum()-np.abs(np.array(r['values']['ggn'])-ref).sum())/den
  point=float(np.nanmean(a)); per=np.nanmean(a,axis=(1,2)); b=[]
  # Shared image resampling across all models and rays, fixed panel.
  for _ in range(10000):b.append(float(np.nanmean(a[:,rng.integers(n,size=n),:])))
  wins=int((per<0).sum());losses=int((per>0).sum())
  out[group+'_'+method]=dict(mean_paired_error_difference=point,ci95=np.quantile(b,[.025,.975]).tolist(),model_differences=per.tolist(),wins=wins,losses=losses,sign_p=float(binomtest(wins,wins+losses,.5,alternative='greater').pvalue) if wins+losses else 1.,valid=int(np.isfinite(a).sum()))
running=0.
for i,k in enumerate(sorted(out,key=lambda k:out[k]['sign_p'])):
 running=max(running,min(1.,(len(out)-i)*out[k]['sign_p']));out[k]['holm_p']=running
save_json(HERE/f'{stage}_inference.json',out)
