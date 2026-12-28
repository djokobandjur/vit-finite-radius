#!/usr/bin/env python3
"""P4.3: source-pinned, frozen-ray E2 numerical-diagnostic integration pilot.

Stages:
  calibrate  - compare historical raw-logit matched-ρ endpoints against P4
               raw definition; calibrate centered along SAME fixed rays on C.
  pilot      - evaluate one E2 sample/model with unchanged P4.1 numerics.py.

Never optimizes original PGD directions. Avoids altering original artifacts.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, pathlib, sys, time, traceback
from contextlib import contextmanager

HERE = pathlib.Path(__file__).resolve().parent
BASE = pathlib.Path(os.environ['FR_LEGACY_STORAGE'])
O = pathlib.Path(os.environ['FR_EXPERIMENT_ROOT'])
DATA = pathlib.Path(os.environ['FR_IMAGENET_VAL'])
RESULT = O/'DECOUPLING_P43_E2_RESULTS_v1'
HELD = O/'DECOUPLING_P3_6_v1/heldout.json'
TIMM_DIR = O/'G1K2_NR_PILOT_v1/runtime_new'
SAMPLES_SHA = '2118e1f6588131fd7a071e14d7967eee618469270c478eaf663764c3a54fd7a6'
HELD_SHA = 'c980da128692ab08cbacad92fc33faa743ea75ecef81d20ee5d938cf51c81e3d'
TARGET=.03; TOL=2e-5
CASES = {
 'deit': ('nr','G1K2_NR_H4_GFD_v1/gpu2/result','deit'),
 'augreg': ('nr','G1K2_NR_H4_GFD_v1/gpu3/result','augreg'),
 'swin': ('nr','G1K2_NR_H4_GFD_v1/gpu4/result','swin'),
 'moco_base': ('sa','G1K2_SA_G1K3_STATIONARITY_v1/gpu1/result','SA1'),
}

def sha(p):
 with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p): return json.loads(pathlib.Path(p).read_text())

def atomic(p,obj):
 p=pathlib.Path(p);p.parent.mkdir(mode=0o2775,parents=True,exist_ok=True)
 tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 try:
  with tmp.open('w') as f:
   json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
  tmp.chmod(0o664);os.replace(tmp,p)
 finally:
  if tmp.exists():tmp.unlink()

def save_tensor(p,obj):
 import torch
 p.parent.mkdir(mode=0o2775,parents=True,exist_ok=True)
 tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 try:
  torch.save(obj,tmp);tmp.chmod(0o664);os.replace(tmp,p)
 finally:
  if tmp.exists():tmp.unlink()

def load_module(name,p):
 spec=importlib.util.spec_from_file_location(name,str(p));mod=importlib.util.module_from_spec(spec)
 sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

class Capture:
 """Captures uncentered and valid-key-row-centered pre-softmax logits."""
 def __init__(self,geom):
  self.geom=geom;self.active=False;self.names=[];self.raw=[];self.centered=[]
 def capture(self,name,z,mask=None):
  if not self.active:return
  z=z.detach();self.names.append(name)
  self.raw.append(self.geom.valid_vector(z,mask,False))
  self.centered.append(self.geom.valid_vector(z,mask,True))
 def run(self,fn):
  self.names=[];self.raw=[];self.centered=[];self.active=True
  try:
   val=fn();return val,(tuple(self.raw),tuple(self.centered)),tuple(self.names)
  finally:
   self.active=False

class Model:
 def __init__(self,case):
  import torch
  from PIL import Image
  import timm
  self.torch=torch;self.Image=Image
  assert timm.__version__=='1.0.22',(timm.__version__,timm.__file__)
  assert pathlib.Path(timm.__file__).resolve().is_relative_to(TIMM_DIR.resolve()),timm.__file__
  self.case=case;self.family,relative,self.job=CASES[case]
  self.src=O/relative;self.out=RESULT/case
  for filename in ('config.json','samples.json','AC_summary.json','FROZEN.json','S1_native.pt','S1_matched.pt','full_matched.pt','S1_matched.endpoint.json','full_matched.endpoint.json'):
   assert (self.src/filename).is_file(),self.src/filename
  self.cfg=read(self.src/'config.json');self.ac=read(self.src/'AC_summary.json')
  assert self.cfg['samples']==SAMPLES_SHA and sha(self.src/'samples.json')==SAMPLES_SHA
  assert self.cfg['target']==TARGET and self.cfg['tol']==TOL
  self.samples=read(self.src/'samples.json');assert len(self.samples['splits']['C'])==256
  assert self.ac['status']=='COMPLETE'
  frozen=read(self.src/'FROZEN.json')
  assert frozen['AC_sha']==sha(self.src/'AC_summary.json'),'AC-FROZEN hash changed'
  for key in ('S1_native','S1_matched','full_matched'):
   assert frozen['files'][key]==sha(self.src/(key+'.pt')),('FROZEN vector mismatch',key)
  self.bd=load_module(case+'_backend',HERE/self.family/'backend.py')
  self.geom=load_module(case+'_geometry', HERE/'nr/geometry.py')
  if self.family=='nr':
   m,cls,keys,meta=self.bd.build(self.job);self.tf=self.bd.tf(meta['config']);self.ck_sha=meta['sha256'];self.d=meta['dimension']
  else:
   assert self.job=='SA1'
   m,cls,keys,meta=self.bd.build_moco('SA1');self.tf=self.bd.tf();self.ck_sha=meta['sha256'];self.d=meta['dimension']
  self.model=m;self.cls=cls;self.keys=keys;self.meta=meta
  assert self.d==self.cfg['dimension'] and keys==self.cfg['keys']
  for a in self.model.modules():
   if hasattr(a,'fused_attn'):a.fused_attn=False
  self.d,self.call=self.bd.make_space(self.model,self.keys)
  self.capture=Capture(self.geom)
  self.zero=torch.zeros(self.d,device='cuda',dtype=torch.float32)
  self.vectors={}
  for k in ('S1_native','S1_matched','full_matched'):
   p=self.src/(k+'.pt');v=torch.load(p,map_location='cuda',weights_only=True)
   assert isinstance(v,torch.Tensor) and v.numel()==self.d and torch.isfinite(v).all()
   assert v.dtype==torch.float32 and v.ndim==1,(k,v.dtype,v.shape)
   self.vectors[k]=v
  for k in ('S1_matched','full_matched'):
   assert sha(self.src/(k+'.pt'))==read(self.src/(k+'.endpoint.json'))['sha256']
  self.pin=dict(source_config=sha(self.src/'config.json'),checkpoint=self.ck_sha,samples=SAMPLES_SHA,
      historic_matched={k:sha(self.src/(k+'.pt')) for k in ('S1_native','S1_matched','full_matched')},
      nr_backend=sha(HERE/self.family/'backend.py'),numerics=sha(HERE/'numerics.py'),
      torch=str(torch.__version__),timm=timm.__version__)
  print('MODEL BUILT',case,'dim',self.d,'checkpoint',self.ck_sha,flush=True)

 def get_batch(self,rows):
  import torch
  xs=[];ys=[]
  for item in rows:
   with self.Image.open(DATA/item['path']) as im:xs.append(self.tf(im.convert('RGB')))
   ys.append(int(item['label']))
  return torch.stack(xs).cuda(),torch.tensor(ys,device='cuda')

 def enable_capture(self):
  if self.family=='nr':
   _,names=self.bd.instrument(self.model,self.cls,self.job,self.capture)
  else:
   _,names=self.bd.instrument(self.model,self.cls,self.capture)
  assert len(names)==(24 if self.job=='swin' else 12),(self.job,names)
  self.names=names

 def prepare_C(self):
  torch=self.torch;self.enable_capture()
  self.c_batch=[];self.c_base=[];order=None
  for a in range(0,256,8):
   x,y=self.get_batch(self.samples['splits']['C'][a:a+8])
   with torch.no_grad():z,(raw,ctr),names=self.capture.run(lambda:self.call(self.zero,x))
   assert z.shape==(len(y),1000),z.shape
   assert order is None or names==order,(names,order)
   order=names
   self.c_batch.append(x)
   self.c_base.append((raw,ctr))
  print('C BASELINE COLLECTED',self.case,'256 images,',len(order),'attention layers',flush=True)

 @property
 def all_pins(self): return self.pin

 def rho(self,v):
  torch=self.torch;assert v.dtype==torch.float32 and v.shape==self.zero.shape
  numer=[0.,0.];denom=[0.,0.];order=None
  with torch.no_grad():
   for x,base in zip(self.c_batch,self.c_base):
    _,test,names=self.capture.run(lambda:self.call(v,x))
    if order is None:order=names
    else:assert names==order
    for k in range(2):
     assert len(base[k])==len(test[k])
     for b,z in zip(base[k],test[k]):
      assert z.shape==b.shape and torch.isfinite(z).all() and torch.isfinite(b).all()
      numer[k]+=float((z-b).double().square().sum())/z.numel()
      denom[k]+=float(b.double().square().sum())/b.numel()
  assert all(d>0 for d in denom)
  return {'raw':math.sqrt(numer[0]/denom[0]),'centered':math.sqrt(numer[1]/denom[1])}

 def calibrate_centered(self,origin,tag):
  src=self.vectors[origin];r1=self.rho(src);trace=[dict(alpha=1.,rho=r1)]
  target=TARGET
  if abs(r1['centered']-target)<=TOL:return src.clone(),trace
  if r1['centered']>target:lo=0.;hi=1.
  else:
   lo=1.;hi=2.
   for _ in range(8):
    r=self.rho((hi*src).contiguous());trace.append(dict(alpha=hi,rho=r))
    if r['centered']>=target:break
    lo=hi;hi*=2
   else:raise RuntimeError(f'Centered rho not bracketed for {tag} by alpha={hi}; do NOT extrapolate silently')
  best=(abs(r1['centered']-target),src.clone(),r1,1.)
  for iteration in range(24):
   mid=(lo+hi)*.5;candidate=(mid*src).contiguous();r=self.rho(candidate)
   trace.append(dict(alpha=mid,rho=r))
   print('CENTERED CALIBRATION',self.case,tag,'step',iteration+1,'alpha',round(mid,8),'rho',r['centered'],flush=True)
   if abs(r['centered']-target)<best[0]:best=(abs(r['centered']-target),candidate,r,mid)
   if best[0]<=TOL:break
   if r['centered']<target:lo=mid
   else:hi=mid
  assert best[0]<=TOL,(tag,best[0],best[2],trace)
  return best[1],trace

 def calibrate(self):
  if self.out.joinpath('calibration.json').exists():
   old=read(self.out/'calibration.json')
   assert old['status']=='PASS' and old['pins']==self.pin
   for key,digest in old['vector_hashes'].items():
    assert sha(self.out/(key+'.pt'))==digest,(key,'existing vector altered')
   print('CALIBRATION REUSED',self.case,flush=True);return
  self.prepare_C();v={};proof={}
  for mode,source in (('S1','S1_matched'),('Full','full_matched')):
   w=self.vectors[source]
   rr=self.rho(w)
   old=read(self.src/(source+'.endpoint.json'))['rho']
   assert old['layer']>=0
   assert abs(rr['raw']-old['layer'])<=4e-5,(mode,'P4 raw vs historical layer rho',rr,old['layer'])
   assert abs(rr['raw']-TARGET)<=TOL,(mode,'historical matched is not P4 raw',rr)
   v[mode+'_raw']=w
   proof[mode+'_raw']=dict(source=source,historical_rho_layer=old['layer'],replayed_rho=rr,alpha=1.,target=TARGET,delta=rr['raw']-old['layer'])
   centered,trace=self.calibrate_centered(source,mode)
   rc=self.rho(centered)
   assert abs(rc['centered']-TARGET)<=TOL
   v[mode+'_centered']=centered
   proof[mode+'_centered']=dict(source=source,alpha=float(centered.double().dot(w.double())/w.double().dot(w.double())),
        rho=rc,trace=trace,target=TARGET)
   print('CALIBRATION',self.case,mode,'raw',rr,'centered',rc,flush=True)
  self.out.mkdir(parents=True,exist_ok=True)
  hashes={}
  for key,w in v.items():
   p=self.out/(key+'.pt')
   if p.exists():
    old=self.torch.load(p,map_location='cpu',weights_only=True)
    assert self.torch.equal(old,w.cpu()),('existing partial vector differs',p)
   else:save_tensor(p,w.cpu())
   hashes[key]=sha(p)
  atomic(self.out/'calibration.json',dict(status='PASS',case=self.case,protocol='P4 raw/centered on C (frozen directions)',
      pins=self.pin,target=TARGET,tol=TOL,metric_definition='pre-softmax attention logits; P4 layer-normalized raw/centered',
      vector_hashes=hashes,diagnostics=proof,source_dir=str(self.src)))
  print('CALIBRATION COMPLETE',self.case,'vectors',len(hashes),flush=True)

 def pilot(self,nimages):
  import torch
  from PIL import Image
  import numerics as N
  assert 1<=nimages<=2
  cal=read(self.out/'calibration.json');assert cal['status']=='PASS' and cal['pins']==self.pin
  v={}
  for k,h in cal['vector_hashes'].items():
   p=self.out/(k+'.pt');assert sha(p)==h
   v[k]=torch.load(p,map_location='cuda',weights_only=True).double()
  assert set(v)=={'S1_raw','S1_centered','Full_raw','Full_centered'}
  assert sha(HELD)==HELD_SHA
  rows=read(HELD)['E2'];assert len(rows)==512 and len({a['path'] for a in rows})==512
  for a in rows[:nimages]:assert (DATA/a['path']).is_file(),a['path']
  self.model.double();self.zero=self.zero.double()
  dest=self.out/'pilot';dest.mkdir(parents=True,exist_ok=True)
  for i,row in enumerate(rows[:nimages]):
   with Image.open(DATA/row['path']) as im:x=self.tf(im.convert('RGB')).unsqueeze(0).cuda().double()
   y=torch.tensor([int(row['label'])],device='cuda')
   for metric in ('raw','centered'):
    path=dest/f'{i:04d}_{metric}.json'
    if path.exists():
     old=read(path)
     assert old['pins']==self.pin and old['vector_hashes']==cal['vector_hashes'] and old['path']==row['path']
     print('SKIP EXISTING',self.case,i,metric,flush=True);continue
    fs=[lambda t,w=v['S1_'+metric]:self.call(t*w,x),lambda t,w=v['Full_'+metric]:self.call(t*w,x)]
    ref=[]
    for k,f in enumerate(fs):
     cp=dest/f'{i:04d}_{metric}_{k}.cache.json'
     identity=dict(case=self.case,metric=metric,i=i,ray=k,path=row['path'],pins=self.pin,
         vector_hashes=cal['vector_hashes'],numerics_sha=sha(HERE/'numerics.py'))
     cache={}
     if cp.exists():
      old=read(cp);assert old['identity']==identity
      cache={float(t):z for t,z in old['nodes'].items()}
      assert all(0<=t<=1 and t*8192==int(t*8192) for t in cache)
     def measure(t):
      z=N.measure(f,y,t,x.device);cache[t]=z
      if len(cache)%32==0:atomic(cp,dict(identity=identity,nodes=cache))
      return z
     z=N.integrate(cache,measure)
     atomic(cp,dict(identity=identity,nodes=cache))
     z['nodes']=[dict(t=t,**node) for t,node in sorted(cache.items())]
     ref.append(z)
    a,b=ref;P=b['L']+b['IG']-a['L']-a['IG'];delta=b['D']-a['D']
    valid=all(z['status']=='PASS' for z in ref)
    results=[N.benchmark(fs,y,method,[a['n'],b['n']]) for method in ('Adaptive-A','Adaptive-B')]
    out=dict(case=self.case,path=row['path'],index=i,metric=metric,pins=self.pin,
      vector_hashes=cal['vector_hashes'],calibration_sha=sha(self.out/'calibration.json'),
      truth=P*delta<0 if valid else None,P=P,D=delta,status='PASS' if valid else 'REVIEW',
      reference=ref,results=results)
    atomic(path,out)
    print('PILOT RESULT',self.case,i,metric,'status',out['status'],
      'truth',out['truth'],'A',results[0]['accepted'],results[0]['pred'],
      'B',results[1]['accepted'],results[1]['pred'],flush=True)
  print('PILOT FINISHED',self.case,flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case',required=True,choices=CASES)
 ap.add_argument('--stage',required=True,choices=('calibrate','pilot'))
 ap.add_argument('--pilot-images',type=int,default=1)
 args=ap.parse_args();os.umask(0o002)
 import torch,timm
 assert torch.cuda.is_available() and torch.cuda.device_count()>=1
 torch.manual_seed(331);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
 m=Model(args.case)
 if args.stage=='calibrate':m.calibrate()
 else:m.pilot(args.pilot_images)

if __name__=='__main__':main()
