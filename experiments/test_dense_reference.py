"""Independent CPU check of archived per-image GGN and Hessian integration."""
import sys,json
from pathlib import Path
import numpy as np, torch
folder=Path(sys.argv[1]).resolve();sys.path.insert(0,str(folder))
import numerics as N
from torch.nn.functional import cross_entropy

torch.set_num_threads(1)
a=torch.tensor([.2,-.1,.3],dtype=torch.float64);b=torch.tensor([.3,.05,-.12],dtype=torch.float64);c=torch.tensor([.1,-.02,0.],dtype=torch.float64);y=torch.tensor([1]);f=lambda t:(a+t*b+t*t*c).unsqueeze(0)
cache={};r=N.integrate(cache,lambda t:N.measure(f,y,t,'cpu'))
assert r['status']=='PASS'
xs,ws=np.polynomial.legendre.leggauss(64);ig=ir=0.
for t,w in zip((xs+1)/2,ws/2):
 z=a+t*b+t*t*c;p=z.softmax(-1);j=b+2*t*c;g=p.clone();g[y]-=1
 ig+=w*(1-t)*float((p*j.square()).sum()-(p*j).sum().square());ir+=w*(1-t)*float(g@(2*c))
assert abs(r['IG']-ig)<=1e-7+1e-3*abs(ig)
assert abs(r['IR']-ir)<=1e-7+1e-3*abs(ir)
node_error=max(abs(v['H']-v['G']-v['R_HVP']) for v in cache.values())
assert node_error<=1e-12
print(json.dumps({'status':'PASS','n':r['n'],'nodes':len(cache),'GGN_integral_error':abs(r['IG']-ig),'residual_integral_error':abs(r['IR']-ir),'H_G_R_node_error':node_error,'closure':r['closure']}))
