"""Weight-only FP64 operator and data loader; no positional parameters changed."""
import math,os,sys
from pathlib import Path
from core import HERE,ROOT,sha,read

def initialize():
 uid='a'+str(os.getuid())
 for key in ('USER','LOGNAME','LNAME','USERNAME'):os.environ[key]=uid
 runtime=ROOT/'G1K2_NR_PILOT_v1/runtime_new'
 bridge=ROOT/'DECOUPLING_P43_E2_Bridge_v1'
 for path in (str(runtime),str(bridge)):
  if path not in sys.path:sys.path.insert(0,path)
 import torch,timm
 assert torch.cuda.is_available() and torch.cuda.device_count()==1,'One CUDA device per process required'
 assert 'H200' in torch.cuda.get_device_name(0),torch.cuda.get_device_name(0)
 assert timm.__version__=='1.0.22' and Path(timm.__file__).resolve().is_relative_to(runtime.resolve()),(timm.__version__,timm.__file__)
 torch.manual_seed(331);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
 return torch,timm

def load_model(name,spec):
 """Fail closed if a checkpoint or its historical constructor has not been resolved."""
 torch,timm=initialize()
 if name in ('augreg_vit_base','swin_base'):
  import worker as W
  alias={'augreg_vit_base':'augreg','swin_base':'swin'}[name]
  assert Path(W.__file__).resolve()==ROOT/'DECOUPLING_P43_E2_Bridge_v1/worker.py'
  old=W.Model(alias)
  assert old.pin['checkpoint']==spec['sha256'],('checkpoint mismatch',name)
  model=old.model
  tf=old.tf
 else:
  from model_sources import construct
  model,tf=construct(name,spec,timm,torch)
 for m in model.modules():
  if hasattr(m,'fused_attn'):m.fused_attn=False
 model=model.eval().requires_grad_(False).cuda()
 with torch.no_grad():model.double()
 return model,tf

def build_space(model,group,expected):
 import torch
 from torch.nn import Linear
 from torch.func import functional_call
 if group=='qkv':
  for m in model.modules():
   if hasattr(m,'qkv') and isinstance(m.qkv,Linear) and hasattr(m,'qkv_bias_separate'):
    m.qkv_bias_separate=True
  suffixes=('.attn.qkv',)
 else:suffixes=('.mlp.fc1','.mlp.fc2')
 # Exclude relative position and continuous position-bias MLPs.
 layers=[(n,m) for n,m in model.named_modules() if isinstance(m,Linear) and any(n.endswith(s) for s in suffixes) and not any(x in n for x in ('rel_pos','cpb'))]
 assert layers,(group,'no Linear modules')
 keys=[n+'.weight' for n,m in layers];base=[m.weight.detach() for n,m in layers]
 num=sum(p.numel() for p in base)
 assert (len(layers),num)==tuple(expected),(group,len(layers),num,expected)
 if group=='mlp':
  a={n.rsplit('.',1)[0] for n,_ in layers if n.endswith('.fc1')};b={n.rsplit('.',1)[0] for n,_ in layers if n.endswith('.fc2')}
  assert a==b and len(a)*2==len(layers)
 class Space:
  def __init__(self):
   self.model=model;self.layers=layers;self.keys=keys;self.base=base
   self.sizes=[p.numel() for p in base];self.d=num
   self.zero=base[0].new_zeros(num);self.norm=math.sqrt(sum(float(p.square().sum()) for p in base))
   self.capture=False;self.outputs={}
   self.handles=[m.register_forward_hook(self.hook(n)) for n,m in layers]
  def hook(self,n):
   def fn(m,args,out):
    if self.capture:self.outputs[n]=out.detach()
   return fn
  def f(self,v,x):
   assert v.shape==(self.d,) and v.dtype==self.zero.dtype
   return functional_call(model,{k:p+vv.reshape_as(p) for k,p,vv in zip(self.keys,self.base,v.split(self.sizes))},(x,),strict=False)
  def recorded(self,v,x):
   self.capture=True;self.outputs={}
   try:
    z=self.f(v,x)
    assert len(self.outputs)==len(self.layers) and set(self.outputs)=={n for n,_ in self.layers}, ('missing hooks',set(self.outputs),set(n for n,_ in self.layers))
    return z.detach(),self.outputs
   finally:self.capture=False;self.outputs={}
  def close(self):
   for h in self.handles:h.remove()
 return Space()

class Batches:
 def __init__(self,rows,tf,batch=8,verify=False):
  import torch
  from PIL import Image
  base=Path('/lustre/data/djoko.bandjur.ftnkm/datasets/ImageNet_val_full/ILSVRC2012_val_imagefolder/val')
  images=[];labels=[];self.rows=rows
  for row in rows:
   rel=Path(row['path']);assert not rel.is_absolute() and '..' not in rel.parts
   with Image.open(base/rel) as im:images.append(tf(im.convert('RGB')))
   labels.append(int(row['label']))
   if verify and 'sha256' in row:assert sha(base/rel)==row['sha256'],rel
  self.b=[]
  for i in range(0,len(rows),batch):
   self.b.append((torch.stack(images[i:i+batch]),torch.tensor(labels[i:i+batch])))
  self.count=len(rows)
 def __iter__(self):
  for x,y in self.b:yield x.to('cuda',dtype=__import__('torch').float64),y.cuda()

def ce(op,v,batches,gradient=False,per_image=False):
 import torch
 from torch.nn import functional as F
 n=batches.count
 total=0.;grad=torch.zeros_like(v) if gradient else None;values=[]
 for x,y in batches:
  with torch.set_grad_enabled(gradient):
   a=v.detach().requires_grad_(gradient)
   losses=F.cross_entropy(op.f(a,x),y,reduction='none')
   total+=float(losses.detach().sum())/n
   if per_image:values.extend(map(float,losses.detach().cpu()))
   if gradient:grad.add_(torch.autograd.grad(losses.sum()/n,a)[0].detach())
 assert math.isfinite(total)
 return (total,grad,values) if per_image else (total,grad)

def ggn(op,q,batches):
 import torch
 from torch.func import jvp,vjp
 out=torch.zeros_like(q)
 for x,y in batches:
  f=lambda v:op.f(v,x)
  with torch.no_grad():
   z,j=jvp(f,(op.zero,),(q,))
   p=z.softmax(-1);u=p*(j-(p*j).sum(-1,keepdim=True))/batches.count
  _,pull=vjp(f,op.zero);out.add_(pull(u)[0].detach())
 assert torch.isfinite(out).all()
 return out

class StreamCalibration:
 def __init__(self,op,batches):self.op,self.batches=op,batches
 def rho(self,v):
  import torch
  nums={'layer':0.,'output':0.};dens=dict(nums)
  with torch.no_grad():
   for x,y in self.batches:
    z,base=self.op.recorded(self.op.zero,x);zz,new=self.op.recorded(v,x)
    z=z-z.mean(-1,keepdim=True);zz=zz-zz.mean(-1,keepdim=True)
    nums['output']+=float((zz-z).square().mean())*len(y)
    dens['output']+=float(z.square().mean())*len(y)
    for k,a in base.items():
     nums['layer']+=float((new[k]-a).square().mean())*len(y)
     dens['layer']+=float(a.square().mean())*len(y)
  assert min(dens.values())>0
  return {k:math.sqrt(nums[k]/dens[k]) for k in nums}
