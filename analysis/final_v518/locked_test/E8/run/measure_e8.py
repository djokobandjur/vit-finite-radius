import torch
import numpy as np
from e8_analysis import POSITIONS,DENSE,unit_summary
from torch.nn.functional import cross_entropy

def layout(op,group):
 modules=dict(op.model.named_modules()); names=[]; heads=[]; ids=[]
 for name,layer in op.layers:
  b=name.rsplit('.',2)[0]
  if b not in names:names.append(b)
  i=names.index(b)
  if group=='qkv':
   h=int(modules[b+'.attn'].num_heads); assert layer.weight.shape[0]%(3*h)==0
   heads.append(h);ids.extend([i]*h)
  else:
   heads.append(None)
   if name.endswith('.fc1'):ids.extend([i]*layer.weight.shape[0])
 assert len(names)==12
 return names,heads,np.array(ids,dtype=np.int64)

def edit(op,k):
 out=[]
 for w in op.base:
  if k==0:
   s=w.abs().amax(1,keepdim=True)/7;s=torch.where(s==0,torch.ones_like(s),s);v=(w/s).round()*s-w
  else:
   t=w.abs().flatten().kthvalue(int(.2*w.numel())).values;v=-w*(w.abs()<=t)
  out.append(v.flatten())
 return torch.cat(out)

def parts(op,v,g,group,heads):
 blocks={}; units={}
 for (name,w),a,b,h in zip(op.layers,v.split(op.sizes),g.split(op.sizes),heads):
  q=(a*b).reshape_as(w.weight); key=name.rsplit('.',2)[0]
  u=q.sum(1).reshape(3,h,-1).sum((0,2)) if group=='qkv' else q.sum(1 if name.endswith('.fc1') else 0)
  units[key]=units.get(key,0)+u;blocks[key]=blocks.get(key,0)+q.sum()
 return torch.stack(list(blocks.values())).detach().cpu().numpy(),torch.cat(list(units.values())).detach().cpu().numpy()

def measure(op,v,x,y,group,heads,dense=False,control=False,restore=True):
 positions=DENSE if dense else POSITIONS
 f=lambda w:op.f(w,x)
 loss=lambda w:cross_entropy(f(w),y)
 bs=[];us=[];cs=[]
 for t in positions:
  w=(v*t).detach().requires_grad_(); c=loss(w);g=torch.autograd.grad(c,w)[0];b,u=parts(op,v,g,group,heads);bs.append(b);us.append(u);cs.append(float(c.detach()))
 with torch.no_grad():
  z,j=torch.func.jvp(f,(op.zero,),(v,));p=z.softmax(-1);u=p*(j-(p*j).sum(-1,keepdim=True))
 w=op.zero.detach().requires_grad_();g=torch.autograd.grad(f(w),w,u)[0];gb,gu=parts(op,v,g,group,heads)
 checks=np.full(4,np.nan)
 if control:
  with torch.no_grad():
   for i,t in enumerate((0.,.5,1.)):
    _,j=torch.func.jvp(loss,(v*t,),(v,));checks[i]=float(j)
   checks[3]=float((u*torch.func.jvp(f,(op.zero,),(v,))[1]).sum())
 back=[]
 if restore:
  names=[n.rsplit('.',2)[0] for n,_ in op.layers]
  with torch.no_grad():
   for b in dict.fromkeys(names):
    w=torch.cat([torch.zeros_like(a) if n==b else a for n,a in zip(names,v.split(op.sizes))]);back.append(float(loss(w)))
 F=np.stack(us);return dict(f=np.stack(bs),ce=np.array(cs),ggn=gb,jvp=checks,back=np.array(back),unit=unit_summary(F,gu),unit_f=F,unit_ggn=gu)
