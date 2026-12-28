import sys,pathlib,json,os,math,traceback,hashlib,fcntl
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'DECOUPLING_P4_NIGHT_v2'))
import inventory as I
from run import Operator
import torch
from torch.nn import functional as F
from PIL import Image
from timm.data import create_transform,resolve_model_data_config
import numerics as N
D=I.D
def setup(name,out):
 torch.manual_seed(331);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert I.sha(I.MAN)=='2118e1f6588131fd7a071e14d7967eee618469270c478eaf663764c3a54fd7a6'
 p=I.ROOT/name
 if not p.exists() and 'betwixt' in name and 'rope' in name:p=I.ROOT/name[:-1]
 cp=p/'model.safetensors'
 if not cp.exists():cp=p/'pytorch_model.bin'
 pin=I.sha(cp);m=I.timm.create_model(name,pretrained=False).eval().requires_grad_(False)
 state=I.load_file(str(cp)) if cp.suffix=='.safetensors' else torch.load(cp,map_location='cpu',weights_only=True)
 removed=[];buffers=dict(m.named_buffers());expected=m.state_dict()
 for k in set(state)-set(expected):
  assert k.endswith(('.relative_position_index','.attn_mask')) and k in buffers,k
  assert state[k].shape==buffers[k].shape and torch.equal(state[k],buffers[k]),('buffer mismatch',k)
  removed.append(k);del state[k]
 m.load_state_dict(state,strict=True);del state
 old=D.parent/'DECOUPLING_P4_0_v1/results'/name/'summary.json'
 if old.exists():
  prev=json.loads(old.read_text());assert prev.get('checkpoint_sha256',pin)==pin
 m=m.cuda();tf=create_transform(**resolve_model_data_config(m),is_training=False)
 for a in m.modules():
  if hasattr(a,'fused_attn'):a.fused_attn=False
 op=Operator(m,name);d=op.d;batch=4;man=json.loads(I.MAN.read_text());data={}
 for s,n in [('A',1280),('C',256)]:
  rows=man['splits'][s];assert len(rows)==n;xs=[];ys=[]
  for r in rows:
   with Image.open(I.DATA/r['path']) as im:xs.append(tf(im.convert('RGB')))
   ys.append(r['label'])
  data[s]=(torch.stack(xs),torch.tensor(ys))
 def batches(s,dtype=torch.float32):
  x,y=data[s]
  for i in range(0,len(y),batch):yield x[i:i+batch].cuda().to(dtype),y[i:i+batch].cuda()
 def unit(v):return v/v.norm().clamp_min(1e-30)
 def save(k,r):I.save(out/(k+'.json'),r)
 def ck(k,r):
  p=out/(k+'.pt');t=p.with_suffix('.tmp');torch.save(r,t);os.replace(t,p)
 def load(k):return torch.load(out/(k+'.pt'),map_location='cuda',weights_only=True)
 identity=dict(model=name,checkpoint=pin,manifest=I.sha(I.MAN),runner=I.sha(D/'run.py'),torch=str(torch.__version__),timm=I.timm.__version__,dimension=d,removed=sorted(removed))
 assert json.loads((out/'identity.json').read_text())==identity
 zero=torch.zeros(d,device='cuda');f=op.f
 def ce(v,grad=False):
  v=v.detach().requires_grad_(grad);g=torch.zeros_like(v);total=0.
  for x,y in batches('A'):
   with torch.set_grad_enabled(grad):loss=F.cross_entropy(f(v,x),y,reduction='sum')/1280
   total+=float(loss.detach())
   if grad:g+=torch.autograd.grad(loss,v)[0].detach()
  assert math.isfinite(total) and torch.isfinite(g).all();return total,g
 @torch.no_grad()
 def rho(v):
  sums={k:[0.,0.] for k in ('raw','centered')}
  for x,y in batches('C'):
   f(zero,x,True);ref=op.records;f(v,x,True)
   for n,z in ref.items():
    w=op.records[n];valid=torch.isfinite(z)&torch.isfinite(w)
    if op.kind=='swin':
     # Masked windows use -100 additive mask. Derive exact mask from runtime block.
     block=dict(m.named_modules())[n.rsplit('.',1)[0]];mask=getattr(block,'attn_mask',None)
     if mask is not None:
      nw=mask.shape[0];assert z.shape[0]%nw==0;valid=valid & (mask.repeat(z.shape[0]//nw,1,1)[:,None]==0)
    assert valid.any();z=z.double();w=w.double();z=torch.where(valid,z,0);w=torch.where(valid,w,0);N=int(valid.sum())
    for k in sums:
     b,u=z,w
     if k=='centered':
      cnt=valid.sum(-1,keepdim=True).clamp_min(1);b=torch.where(valid,z-z.sum(-1,keepdim=True)/cnt,0);u=torch.where(valid,w-w.sum(-1,keepdim=True)/cnt,0)
     sums[k][0]+=float((u-b).square().sum())/N*len(y);sums[k][1]+=float(b.square().sum())/N*len(y)
  return {k:math.sqrt(a/b) for k,(a,b) in sums.items()}
 return m,op,tf,data,ce,rho,zero

def evaluate(name,phase):
 src=D/'results'/name; out=HERE/'results'/name;out.mkdir(parents=True,exist_ok=True)
 summary=json.loads((src/'summary.json').read_text());assert summary['status']=='COMPLETE_EXPLORATORY'
 assert json.loads((src/'preflight.json').read_text())['status']=='PASS'
 m,op,tf,data,ce,rho,zero=setup(name,src)
 load=lambda k:torch.load(src/(k+'.pt'),map_location='cuda',weights_only=True)
 q=load('spectral')['q'];R=summary['setup']['R']; vectors={}; replay={}; pins={}
 clean=ce(zero)[0];assert abs(clean-summary['setup']['clean'])<2e-5
 for mode in ('S1','Full'):
  entry=summary['results'][mode];key=mode+str(entry['winner']);v=load(key)['best'];pins[key]=I.sha(src/(key+'.pt'))
  c,g=ce(v,True);assert abs(c-entry['CE_A'])<2e-5
  if mode=='S1':g=q*q.dot(g);assert float((v-q*q.dot(v)).norm())<1e-4*R
  step=v+.05*R*g/g.norm().clamp_min(1e-30);step=step*min(1.,R/max(float(step.norm()),1e-30))
  replay[mode]=dict(native_ce=c,norm=float(v.norm()),gradient_norm=float(g.norm()),projected_step_relative=float((step-v).norm()/R))
  for metric in ('raw','centered'):
   k=mode+'_'+metric;w=load(k)['vector'];pins[k]=I.sha(src/(k+'.pt'));a=float(w.dot(v)/v.dot(v));assert a>0 and float((w-a*v).norm())<1e-4*float(w.norm())
   rr=rho(w);cc=ce(w)[0];assert abs(rr[metric]-.03)<=2e-5 and abs(cc-entry[metric]['CE_A'])<2e-5
   replay[k]=dict(alpha=a,rho=rr,ce=cc);vectors[k]=w.double()
  if 'swin' in name or 'beit' in name:
   replay[mode]['radius_scan']=[dict(alpha=a,CE=ce(a*v)[0]) for a in (0.,.025,.05,.07104492292649336,.1,.2,.29174805201229614,.5,.75,1.,1.5,2.5)]
 I.save(out/'replay.json',dict(status='PASS',clean=clean,diagnostics=replay,pins=pins))
 m.double()
 # Operator stores RoPE phase arrays in FP64; other index arrays remain integral.
 held=HERE.parent/'DECOUPLING_P3_6_v1/heldout.json';assert I.sha(held)=='c980da128692ab08cbacad92fc33faa743ea75ecef81d20ee5d938cf51c81e3d'
 rows=json.loads(held.read_text())['E3'];assert len(rows)==512
 if phase=='pilot':rows=rows[:2]
 dest=out/phase;dest.mkdir(exist_ok=True)
 for i,row in enumerate(rows):
  for metric in ('raw','centered'):
   path=dest/f'{i:04d}_{metric}.json'
   if path.exists():
    old=json.loads(path.read_text());assert old['pins']==pins and old['path']==row['path'];continue
   with Image.open(I.DATA/row['path']) as im:x=tf(im.convert('RGB')).unsqueeze(0).cuda().double()
   y=torch.tensor([row['label']],device='cuda');fs=[lambda t,v=v:op.f(t*v,x) for v in (vectors['S1_'+metric],vectors['Full_'+metric])]
   rr=[]
   for f in fs:
    cache={};z=N.integrate(cache,lambda t:N.measure(f,y,t,x.device));z['nodes']=[dict(t=t,**v) for t,v in sorted(cache.items())];rr.append(z)
   a,b=rr;P=b['L']+b['IG']-a['L']-a['IG'];delta=b['D']-a['D'];valid=all(z['status']=='PASS' for z in rr)
   results=[N.benchmark(fs,y,k,[a['n'],b['n']]) for k in ('Adaptive-A','Adaptive-B')]
   I.save(path,dict(path=row['path'],metric=metric,pins=pins,truth=P*delta<0 if valid else None,P=P,D=delta,status='PASS' if valid else 'REVIEW',reference=rr,results=results))
   print(name,i,metric,valid,flush=True)
 I.save(dest/'summary.json',dict(status='COMPLETE',contrasts=2*len(rows)))
if __name__=='__main__':
 slot=int(sys.argv[1]);phase=sys.argv[2];assert phase in ('pilot','full')
 for idx in {2:[1,5,6,7],5:[8],6:[9,2,0]}[slot]:
  name=I.MODELS[idx]
  try:evaluate(name,phase)
  except Exception:
   traceback.print_exc();raise
  torch.cuda.empty_cache()
