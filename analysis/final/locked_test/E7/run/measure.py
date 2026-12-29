import torch
import torch.nn.functional as F

def blocks(op,v,w):
 out={}
 for k,a,b in zip(op.keys,v.split(op.sizes),w.split(op.sizes)):
  name=k.split('.attn.qkv')[0] if '.attn.qkv' in k else k.split('.mlp.fc')[0]
  out[name]=out.get(name,0)+(a*b).sum()
 return torch.stack(list(out.values())).detach()

def measure(op,v,x,y):
 def loss(w):return F.cross_entropy(op.f(w,x),y)
 def grad(t):
  w=(v*t).detach().requires_grad_();return blocks(op,v,torch.autograd.grad(loss(w),w)[0])
 z=op.zero.detach().requires_grad_(); c=loss(z); g=torch.autograd.grad(c,z,create_graph=True)[0]
 h=torch.autograd.grad((g*v).sum(),z)[0]; clean=blocks(op,v,g); hes=clean+.5*blocks(op,v,h)
 del g,h,c,z
 f=lambda w:op.f(w,x)
 with torch.no_grad():
  logits,j=torch.func.jvp(f,(op.zero,),(v,)); p=logits.softmax(-1); u=p*(j-(p*j).sum(-1,keepdim=True)); delta=float(loss(v)-loss(op.zero))
 w=op.zero.detach().requires_grad_(); gg=torch.autograd.grad(f(w),w,u)[0]; ggn=clean+.5*blocks(op,v,gg)
 del gg,w
 nodes={0.:clean}
 def at(t):
  if t not in nodes:nodes[t]=grad(t)
  return nodes[t]
 def sim(n):return sum((1 if k in (0,n) else 4 if k%2 else 2)*at(k/n) for k in range(n+1))/(3*n)
 old=sim(8); history=[]
 for n in (16,32,64,128,256,512):
  ref=sim(n); scale=float(ref.abs().sum()); conv=float((ref-old).abs().sum()); closure=abs(float(ref.sum())-delta); ok=conv<=1e-10+1e-3*scale and closure<=1e-9+1e-3*scale
  history.append(dict(n=n,closure=closure,convergence=conv,scale=scale,ok=ok))
  if ok:break
  old=ref
 m1=at(.5); m2=(at(.25)+at(.75))/2; ig=sum(at((k+.5)/5) for k in range(5))/5
 vals=dict(clean=clean,ggn=ggn,hessian=hes,m1=m1,m2=m2,ig5=ig,reference=ref)
 assert all(torch.isfinite(a).all() for a in vals.values())
 return dict(delta=delta,history=history,values={k:a.cpu().tolist() for k,a in vals.items()},nodes={str(k):a.cpu().tolist() for k,a in nodes.items()})
