"""FP64 E5-B ray measurements. One image / two rays / one calibration atomically.
No reference integrals, no image-dependent ray adjustment.
"""
import math
import torch
import torch.nn.functional as F
from core import save_json
NODES=(('0',0.),('125',.125),('25',.25),('50',.5),('75',.75),('875',.875))

def measure(op,v,x,y,audit=False):
 result={};audit_ok=True
 for label,t in NODES:
  t0=torch.tensor(t,device=x.device,dtype=torch.float64)
  f=lambda u:op.f(u*v,x)
  with torch.no_grad():
   z,j=torch.func.jvp(f,(t0,),(torch.ones_like(t0),))
   assert z.shape==(1,1000) and torch.isfinite(z).all() and torch.isfinite(j).all()
   p=z.softmax(-1);mean=(p*j).sum(-1,keepdim=True)
   L=float((mean-j).gather(-1,y.view(-1,1)).sum())
   G=float((p*(j-mean).square()).sum())
   ce=float(F.cross_entropy(z,y))
  result['CE'+label]=ce;result['L'+label]=L;result['G'+label]=G
  if audit:
   w=t0.detach().clone().requires_grad_(True)
   c=F.cross_entropy(f(w),y)
   reverse=float(torch.autograd.grad(c,w)[0]);h=1e-4
   with torch.no_grad():fd=float((F.cross_entropy(f(t0+h),y)-F.cross_entropy(f(t0-h),y))/(2*h))
   audit_ok &= abs(reverse-L)<=1e-9+1e-6*abs(L) and abs(fd-L)<=2e-8+2e-4*abs(L)
 with torch.no_grad():result['CE1']=float(F.cross_entropy(op.f(v,x),y))
 result['audit']='PASS' if audit and audit_ok else 'FAIL' if audit else ''
 assert all(math.isfinite(w) for k,w in result.items() if k!='audit')
 return result

def evaluate_pair(op,tf,sample,st,calibration,audit=False):
 from PIL import Image
 from pathlib import Path
 from core import sha
 data=Path('/lustre/data/djoko.bandjur.ftnkm/datasets/ImageNet_val_full/ILSVRC2012_val_imagefolder/val')
 rel=Path(sample['path']);assert not rel.is_absolute() and '..' not in rel.parts
 if 'sha256' in sample:assert sha(data/rel)==sample['sha256'],('Image bytes changed',rel)
 with Image.open(data/rel) as im:x=tf(im.convert('RGB')).unsqueeze(0).to('cuda',dtype=torch.float64)
 y=torch.tensor([int(sample['label'])],device='cuda')
 rows=[]
 for ray in ('S1','Full'):
  alpha=st['calibration'][f'{ray}_{calibration}']['alpha']
  vec=st[ray].to('cuda')*alpha
  res=measure(op,vec,x,y,audit)
  rows.append(dict(model=st['name'],group=st['group'],calibration=calibration,image_id=sample['image_id'],ray=ray,**res))
 return rows


def audit_counts(folder,n):
 from core import read
 failed=total=0
 for i in range(0,n,50):
  for cal in ('layer','output'):
   rows=read(folder/f'{i:04d}_{cal}.json')['rows']
   assert len(rows)==2
   for row in rows:
    assert row['audit'] in ('PASS','FAIL')
    total+=1;failed+=row['audit']=='FAIL'
 return failed,total
