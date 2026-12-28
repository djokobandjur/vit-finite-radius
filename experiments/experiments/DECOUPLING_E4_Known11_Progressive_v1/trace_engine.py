"""Opt-in *shadow* Adaptive-B instrumentation; numeric operations copied unchanged.
Requires original numerics.py in sys.path. Do NOT overwrite original file.
Run P6 original replay regression before prospective use. See README.
"""
import hashlib
from pathlib import Path
import numerics as _base
if hashlib.sha256(Path(_base.__file__).read_bytes()).hexdigest() != "c41ae6315c8cdaac194639efd46435e59135e8b561fce55f9697dcbcb3be7a26":
    raise RuntimeError("Frozen P4/P6 numerics.py SHA-256 mismatch: refuse instrumentation")
measure=_base.measure
integrate=_base.integrate
import torch, math, time
adaptive_simpson=_base.adaptive_simpson

def benchmark(fs,y,method,ns):
 counts=dict(forward=0,jvp=0,hvp=0); caches=[{},{}];device=y.device; trace=[]
 def node(i,t,res):
  c=caches[i]
  if t not in c:
   a=torch.tensor(t,device=device,dtype=torch.float64);one=torch.ones_like(a);f=fs[i]
   z,j=torch.autograd.functional.jvp(f,a,one);counts['jvp']+=1
   p=z.detach().softmax(-1);g=p-torch.nn.functional.one_hot(y,z.shape[-1]);G=(p*j.square()).sum()-(p*j).sum(-1).square().sum()
   q=dict(G=float(G),L=float((g*j).sum()),CE=float(torch.nn.functional.cross_entropy(z,y,reduction='sum')))
   if res:
    _,r=torch.autograd.functional.hvp(lambda u:(f(u)*g).sum(),a,one);counts['hvp']+=1;q['R']=float(r)
   assert all(math.isfinite(v) for v in q.values());c[t]=q
  return c[t]
 def ce(i,t):
  with torch.no_grad():z=fs[i](torch.tensor(t,device=device,dtype=torch.float64));counts['forward']+=1;return float(torch.nn.functional.cross_entropy(z,y,reduction='sum'))
 def integrate(i,n,res):
  for j in range(n):node(i,j/n,res)
  c=caches[i];return c[0]['L']+adaptive_simpson(c,n,'G'),adaptive_simpson(c,n,'R') if res else 0.
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();baseline=torch.cuda.memory_allocated();start=time.perf_counter()
 accepted=True;pred=None;pc=None;dc=None;used=None
 if method=='CE-only':dc=ce(1,1)-ce(0,1);dc-=ce(1,0)-ce(0,0)
 elif method.startswith('Dense'):
  res=method=='Dense-Full';v=[integrate(i,ns[i],res) for i in range(2)];pc=v[1][0]-v[0][0];dc=pc+v[1][1]-v[0][1] if res else ce(1,1)-ce(0,1)-caches[1][0]['CE']+caches[0][0]['CE'];pred=pc*dc<0;used=ns
 else:
  res=method=='Adaptive-A';prev=None;accepted=False
  if not res:
   for i in range(2):node(i,0,False)
   dc=ce(1,1)-ce(0,1)-caches[1][0]['CE']+caches[0][0]['CE']
  for n in (2,4,8,16,32,64):
   v=[integrate(i,n,res) for i in range(2)];pc=v[1][0]-v[0][0]
   if res:dc=pc+v[1][1]-v[0][1]
   u=None
   if prev is not None:
    u=abs(pc-prev[0])/(abs(pc)+1e-15)
    if res:u=max(u,abs(dc-prev[1])/(abs(dc)+1e-15))
    if u<(.25 if res else .5):accepted=True
   trace.append(dict(n=n,P=pc,D=dc,relative_change=u,threshold=(.25 if res else .5),accepted=accepted,sign_reversal=bool(pc*dc<0)))
   if accepted:break
   prev=(pc,dc)
  used=[n,n];pred=pc*dc<0 if accepted else None
 torch.cuda.synchronize();elapsed=time.perf_counter()-start
 return dict(method=method,seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline,counts=counts,n=used,P=pc,D=dc,accepted=accepted,pred=pred,adaptive_trace=trace,observed_nodes=[dict(ray=i,t=t,**q) for i,c in enumerate(caches) for t,q in sorted(c.items())])

