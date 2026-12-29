import torch
from measure import measure
class Op:
 keys=['blocks.0.attn.qkv.weight','blocks.1.attn.qkv.weight'];sizes=[2,2];zero=torch.zeros(4,dtype=torch.float64)
 def f(self,w,x):
  a,b=w.split(2);z=torch.sin(a+x)*torch.exp(b*.1);return torch.stack((z.sum(),z.square().sum())).reshape(1,2)
o=Op();v=torch.tensor([.1,-.2,.3,.1],dtype=torch.float64);r=measure(o,v,torch.tensor([.4,.7],dtype=torch.float64),torch.tensor([1]));assert r['history'][-1]['ok'];assert abs(sum(r['values']['reference'])-r['delta'])<1e-8;print('CPU PASS',r['history'])
