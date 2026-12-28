import torch, math, time
def adaptive_simpson(cache,n,k):
 return sum((1 if j==0 else 4 if j%2 else 2)*(1-j/n)*cache[j/n][k] for j in range(n))/(3*n)
def benchmark(fs,y,method,ns):
 counts=dict(forward=0,jvp=0,hvp=0); caches=[{},{}];device=y.device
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
   if prev is not None:
    u=abs(pc-prev[0])/(abs(pc)+1e-15)
    if res:u=max(u,abs(dc-prev[1])/(abs(dc)+1e-15))
    if u<(.25 if res else .5):accepted=True;break
   prev=(pc,dc)
  used=[n,n];pred=pc*dc<0 if accepted else None
 torch.cuda.synchronize();elapsed=time.perf_counter()-start
 return dict(method=method,seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline,counts=counts,n=used,P=pc,D=dc,accepted=accepted,pred=pred)

def simpson(vals,n):
 return sum((1 if j in (0,n) else 4 if j%2 else 2)*vals[j] for j in range(n+1))/(3*n)
def integrate(cache,measure):
 prev=None; streak=0; history=[]
 for n in (4,8,16,32,64,128,256,512,1024,2048,4096,8192):
  for j in range(n+1):
   t=j/n
   if t not in cache:cache[t]=measure(t)
  G,R=[simpson([(1-j/n)*cache[j/n][k] for j in range(n+1)],n) for k in ('G','R_HVP')]
  damage=cache[1.]['CE']-cache[0.]['CE'];L=cache[0.]['grad'];closure=damage-L-G-R
  err=[abs(G-prev[0]),abs(R-prev[1])] if prev else None
  tol=[1e-7+1e-3*abs(G),1e-7+1e-3*abs(R)]
  ct=1e-7+1e-3*max(abs(damage),abs(L),abs(G),abs(R))
  good=err is not None and all(e<=v for e,v in zip(err,tol)) and abs(closure)<=ct
  streak=streak+1 if good else 0
  history.append(dict(n=n,IG=G,IR=R,closure=closure,changes=err,tolerances=tol,closure_tol=ct))
  if streak>=2:break
  prev=(G,R)
 return dict(D=damage,L=L,IG=G,IR=R,closure=closure,n=n,status='PASS' if streak>=2 else 'REVIEW',history=history)
def measure(f,y,t,device):
 a=torch.tensor(t,dtype=torch.float64,device=device);one=torch.ones_like(a)
 z,j=torch.autograd.functional.jvp(f,a,one);p=z.detach().softmax(-1);g=p-torch.nn.functional.one_hot(y,z.shape[-1]);ce=lambda z:torch.nn.functional.cross_entropy(z,y,reduction='sum')
 G=(p*j.square()).sum()-(p*j).sum(-1).square().sum();grad=(g*j).sum()
 _,R=torch.autograd.functional.hvp(lambda u:(f(u)*g).sum(),a,one);_,H=torch.autograd.functional.hvp(lambda u:ce(f(u)),a,one)
 out=dict(CE=float(ce(z)),grad=float(grad),G=float(G),R_HVP=float(R),H=float(H))
 assert all(math.isfinite(v) for v in out.values()) and z.dtype==torch.float64
 assert abs(float(H-G-R))<=max(1e-6,.005*max(abs(float(H)),abs(float(G+R))))
 return out
