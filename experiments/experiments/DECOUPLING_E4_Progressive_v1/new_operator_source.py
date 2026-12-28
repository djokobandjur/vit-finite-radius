import inventory as I
import hashlib
import torch, json, pathlib, fcntl, os, math, traceback, sys, time
from torch.nn import functional as F
from torch.func import functional_call
from PIL import Image
from timm.data import create_transform,resolve_model_data_config
D=I.D
# Attention interception is restricted to the attention module's own softmax.
class Operator:
 def __init__(self,m,name):
  self.m=m;self.name=name;self.capture=False;self.records={};self.active=None;self.v=None;self.parts=[];self.handles=[]
  self.attns=[(n,a) for n,a in m.named_modules() if n.endswith('.attn') and hasattr(a,'qkv')]
  assert self.attns
  self.kind='rope' if 'rope' in name else 'relpos' if 'relpos' in name else 'swin' if 'swin' in name else 'beit' if 'beit' in name else 'ape'
  if self.kind=='ape':self.d=m.pos_embed.numel()
  elif self.kind=='rope':
   self.d=2; b=m.rope.pos_embed;assert b.shape==(256,128)
   # timm concatenates sin then cos; recover the spatial phase increments.
   s,c=b.double().chunk(2,-1);z=torch.complex(c,s).reshape(16,16,-1)
   dy=torch.angle(z[1,0]*z[0,0].conj());dx=torch.angle(z[0,1]*z[0,0].conj());a=torch.arange(16,device=b.device,dtype=torch.float64)
   self.py=(a[:,None,None]*dy).expand(16,16,-1).reshape(256,-1);self.px=(a[None,:,None]*dx).expand(16,16,-1).reshape(256,-1)
   assert float((z.reshape(256,-1)-z[0,0]*torch.exp(1j*(self.py+self.px))).abs().max())<2e-5
  else:
   offset=0
   for n,a in self.attns:
    if self.kind=='relpos':idx=a.rel_pos.relative_position_index;h=a.rel_pos.mlp.fc2.out_features
    elif self.kind=='swin':idx=a.relative_position_index;h=a.num_heads
    else:idx=a.relative_position_index;h=a.relative_position_bias_table.shape[1]
    k=int(idx.max())+1;N=math.isqrt(idx.numel());assert N*N==idx.numel();self.parts.append((n,offset,k,h,idx.reshape(N,N)));offset+=k*h
   self.d=offset
  self.byname={p[0]:p for p in self.parts}
  for n,a in self.attns:
   self.handles.append(a.register_forward_pre_hook(lambda mod,args,n=n:setattr(self,'active',n)))
   self.handles.append(a.register_forward_hook(lambda mod,args,out:setattr(self,'active',None)))
  self.orig_tensor=torch.Tensor.softmax;self.orig_f=F.softmax
 def f(self,v,x,capture=False):
  self.v=v;self.capture=capture;self.records={};self.active=None
  def intercept(z,dim):
   n=self.active
   if n is None or z.ndim<3 or dim not in (-1,z.ndim-1):return z
   if n in self.byname:
    _,o,k,h,idx=self.byname[n];N=idx.shape[0];assert z.shape[-2:]==(N,N) and z.shape[-3]==h
    delta=v[o:o+k*h].reshape(k,h)[idx].permute(2,0,1);z=z+delta
   if capture:
    assert n not in self.records,('duplicate attention softmax',n)
    self.records[n]=z.detach()
   return z
  def ts(z,dim=None,*a,**kw):return self.orig_tensor(intercept(z,dim),dim,*a,**kw)
  def fs(z,dim=None,*a,**kw):
   zz=intercept(z,dim);return self.orig_tensor(zz,dim,dtype=kw.get('dtype'))
  torch.Tensor.softmax=ts;F.softmax=fs
  try:
   params={}
   if self.kind=='ape':params={'pos_embed':self.m.pos_embed+v.reshape_as(self.m.pos_embed)}
   elif self.kind=='rope':
    b=self.m.rope.pos_embed;s,c=b.chunk(2,-1);p=(v[0]*self.py+v[1]*self.px).to(b.dtype);params={'rope.pos_embed':torch.cat((s*p.cos()+c*p.sin(),c*p.cos()-s*p.sin()),-1)}
   z=functional_call(self.m,params,(x,),strict=False)
   if capture:assert set(self.records)=={n for n,a in self.attns},('missing attention',set(self.records))
   return z
  finally:torch.Tensor.softmax=self.orig_tensor;F.softmax=self.orig_f;self.active=None

