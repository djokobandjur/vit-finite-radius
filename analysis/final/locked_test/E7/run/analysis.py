from core import *
import numpy as np
from scipy.stats import rankdata

def analyze(folder):
 out=[]
 for d in sorted(folder.iterdir()):
  if not d.is_dir():continue
  files=sorted(d.glob('[0-9][0-9][0-9][0-9].json')); errors={}; contrasts={}; unresolved=0; total=0
  for p in files:
   r=read(p)['rays']
   for a in r.values():
    total+=1
    if not a['history'][-1]['ok']:unresolved+=1;continue
    ref=np.array(a['values']['reference']);den=np.abs(ref).sum()
    if den<=1e-15:continue
    for k,v in a['values'].items():
     if k=='reference':continue
     v=np.array(v);rho=np.corrcoef(rankdata(v),rankdata(ref))[0,1] if np.std(v)>0 and np.std(ref)>0 else None
     errors.setdefault(k,[]).append([float(np.abs(v-ref).sum()/den),int(v.argmax()==ref.argmax()),int(np.abs(v).argmax()==np.abs(ref).argmax()),rho])
   for cal in ('layer','output'):
    a,b=[r[cal+'_'+k] for k in ('S1','Full')]
    if not all(z['history'][-1]['ok'] for z in (a,b)):continue
    diff={k:np.array(b['values'][k])-np.array(a['values'][k]) for k in a['values']};ref=diff['reference'];valid=np.abs(ref)>1e-10
    keep=np.abs(4/3*(diff['m2']-diff['m1']))<np.abs(diff['m1']);wrong=np.sign(diff['m1'])!=np.sign(ref)
    c=contrasts.setdefault(cal,[0,0,0,0]);c[0]+=int(valid.sum());c[1]+=int((valid&wrong).sum());c[2]+=int((valid&keep).sum());c[3]+=int((valid&keep&wrong).sum())
  out.append(dict(job=d.name,images=len(files),rays=total,unresolved=unresolved,methods={k:dict(n=len(v),median_error=float(np.median([x[0] for x in v])),top_positive=float(np.mean([x[1] for x in v])),top_absolute=float(np.mean([x[2] for x in v])),spearman=float(np.mean([x[3] for x in v if x[3] is not None])) if any(x[3] is not None for x in v) else None) for k,v in errors.items()},contrasts=contrasts))
 return out
if __name__=='__main__':
 import sys
 stage=sys.argv[1];save_json(HERE/f'{stage}_summary.json',analyze(HERE/'results'/stage))
