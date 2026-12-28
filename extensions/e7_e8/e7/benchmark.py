import torch,time,statistics
import torch.nn.functional as F
from measure import blocks

def benchmark(op,v,x,y):
 def loss(w):return F.cross_entropy(op.f(w,x),y)
 def grad(t):
  w=(v*t).detach().requires_grad_();return blocks(op,v,torch.autograd.grad(loss(w),w)[0])
 def endpoint():
  with torch.no_grad():return loss(v)-loss(op.zero)
 def hessian():
  z=op.zero.detach().requires_grad_();g=torch.autograd.grad(loss(z),z,create_graph=True)[0];h=torch.autograd.grad((g*v).sum(),z)[0];return blocks(op,v,g)+.5*blocks(op,v,h)
 def ggn():
  f=lambda w:op.f(w,x)
  with torch.no_grad():
   z,j=torch.func.jvp(f,(op.zero,),(v,));p=z.softmax(-1);u=p*(j-(p*j).sum(-1,keepdim=True))
  w=op.zero.detach().requires_grad_();g=torch.autograd.grad(f(w),w,u)[0];return grad(0)+.5*blocks(op,v,g)
 methods=dict(endpoint=endpoint,clean=lambda:grad(0),ggn=ggn,hessian=hessian,m1=lambda:grad(.5),m2=lambda:(grad(.25)+grad(.75))/2,ig5=lambda:sum(grad((k+.5)/5) for k in range(5))/5)
 out={}
 for name,fn in methods.items():
  fn();torch.cuda.synchronize();times=[];peaks=[]
  for _ in range(5):
   torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();t=time.perf_counter();a=fn();torch.cuda.synchronize();times.append(time.perf_counter()-t);peaks.append(torch.cuda.max_memory_allocated()-base);assert torch.isfinite(a).all();del a
  out[name]=dict(seconds=times,median=statistics.median(times),extra_peak_bytes=peaks)
 return out
