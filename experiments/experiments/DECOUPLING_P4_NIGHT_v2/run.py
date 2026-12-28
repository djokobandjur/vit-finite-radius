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

APE_NAMES={I.MODELS[1],I.MODELS[5]}
APE_ROOT=D.parent/'DECOUPLING_P4_APE_Pipeline_v1'
def import_ape(name,identity,ggn,ck,save):
 src=APE_ROOT/'results'/name
 assert I.sha(APE_ROOT/'run.py')=='84273e1109e67b466fed2e4ff6809e5d1f1ca5b76f9c15e2a0141cefa0c4e5d7'
 assert I.sha(APE_ROOT/'inventory.py')=='492143f4e9352a5804bacdb651c4b95c6d19308fa36b67f17c95fcbcec295d83'
 with (src/'lock').open('rb') as lock:
  fcntl.flock(lock,fcntl.LOCK_SH)
  meta=json.loads((src/'identity.json').read_text());summary=json.loads((src/'summary.json').read_text())
  assert summary['status']=='SPECTRAL_PASS' and summary['identity']==meta
  for k in ('model','checkpoint','manifest','torch','timm'):assert meta[k]==identity[k],k
  assert meta['batch']==4 and meta['runner']==I.sha(APE_ROOT/'run.py') and meta['inventory']==I.sha(APE_ROOT/'inventory.py')
  assert json.loads((src/'preflight.json').read_text())['status']=='PASS'
  sp=torch.load(src/'spectral.pt',map_location='cuda',weights_only=True);q=sp['q']
  assert q.shape==(identity['dimension'],) and torch.isfinite(q).all() and abs(float(q.norm())-1)<1e-5
  w=ggn(q);lam=float(q.dot(w));res=float((w-lam*q).norm()/max(abs(lam),1e-30))
  assert lam>0 and res<.001 and abs(lam-sp['lam'])<=1e-5*max(abs(lam),1e-12),(lam,res,sp['lam'])
  save('spectral_import',dict(source=str(src),source_sha=I.sha(src/'spectral.pt'),source_identity=meta,original_residual=sp['residual'],replayed_residual=res,replayed_lambda=lam))
  ck('spectral',dict(q=q,lam=lam,residual=res,iteration=sp['iteration']))
  print('APE IMPORT PASS',name,lam,res,flush=True)

def run(name,out):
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
 identity=dict(model=name,checkpoint=pin,manifest=I.sha(I.MAN),runner=I.sha(pathlib.Path(__file__)),torch=str(torch.__version__),timm=I.timm.__version__,dimension=d,removed=sorted(removed))
 if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==identity
 else:save('identity',identity)
 zero=torch.zeros(d,device='cuda');f=op.f
 if not (out/'preflight.json').exists():
  tests=[];x,y=next(batches('A'));m.double();x=x.double()
  for i in range(4):
   xx=x[i:i+1];yy=y[i:i+1]
   for j in range(2):
    v=unit(torch.randn(d,device='cuda',dtype=torch.float64));t=torch.zeros((),device='cuda',dtype=torch.float64);one=torch.ones_like(t);fun=lambda a:f(a*v,xx)
    z,jv=torch.autograd.functional.jvp(fun,t,one);p=z.softmax(-1);g=p-F.one_hot(yy,1000);G=(p*jv.square()).sum()-(p*jv).sum().square();_,R=torch.autograd.functional.hvp(lambda a:(fun(a)*g.detach()).sum(),t,one);_,H=torch.autograd.functional.hvp(lambda a:F.cross_entropy(fun(a),yy),t,one)
    fd=(fun(t+.001)-fun(t-.001))/.002;err=float((fd-jv).norm()/jv.norm().clamp_min(1e-12));cl=float(abs(H-G-R));ze=float((z-m(xx)).abs().max());assert ze<1e-8 and err<.01 and cl<max(1e-6,.005*float(abs(H))), (ze,err,cl)
    f(t*v,xx,True);tests.append(dict(image=i,direction=j,zero=ze,jvp_fd=err,G=float(G),R=float(R),H=float(H),closure=cl))
  m.float();save('preflight',dict(status='PASS',tests=tests))
 def ggn(v):
  acc=torch.zeros_like(v)
  for x,y in batches('A'):
   z,j=torch.autograd.functional.jvp(lambda u:f(u,x),zero,v);p=z.softmax(-1);w=p*(j-(p*j).sum(-1,keepdim=True));u=zero.detach().requires_grad_();acc+=torch.autograd.grad(f(u,x),u,w.detach())[0].detach()/1280
  assert torch.isfinite(acc).all();return acc
 if not (out/'spectral.pt').exists() and name in APE_NAMES:
  import_ape(name,identity,ggn,ck,save)
 if not (out/'spectral.pt').exists():
  if d==2:
   M=torch.stack([ggn(v) for v in torch.eye(2,device='cuda')],1);assert torch.allclose(M,M.T,rtol=1e-3,atol=1e-7);ev,Q=torch.linalg.eigh((M+M.T)/2);q=Q[:,-1];ck('spectral',dict(q=q,lam=float(ev[-1]),residual=float((M@q-ev[-1]*q).norm()/ev[-1].abs().clamp_min(1e-30)),matrix=M))
  else:
   r=load('power') if (out/'power.pt').exists() else dict(v=unit(torch.randn_like(zero)),iteration=0);v=r['v']
   for i in range(r['iteration'],100):
    w=ggn(v);lam=float(v.dot(w));res=float((w-lam*v).norm()/max(abs(lam),1e-30));print(name,'GGN',i+1,lam,res,flush=True)
    if res<.001 and lam>0:ck('spectral',dict(q=v,lam=lam,residual=res,iteration=i+1));break
    v=unit(w);ck('power',dict(v=v,iteration=i+1))
   else:raise RuntimeError('GGN eigenpair did not converge')
 sp=load('spectral');q=sp['q'];assert sp['lam']>0 and sp['residual']<.001;save('spectral',dict(eigenvalue=sp['lam'],relative_residual=sp['residual']))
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
 def cal(v,metric):
  lo=0.;hi=1.;trace=[]
  def ev(t):
   r=rho(t*v)[metric];trace.append((t,r));print(name,'CAL',metric,t,r,flush=True);return r
  rr=ev(hi)
  for _ in range(14):
   if rr>=.03:break
   lo=hi;hi*=2;rr=ev(hi)
  assert rr>=.03,'unbracketed'
  for _ in range(28):
   t,r=min(trace,key=lambda x:abs(x[1]-.03))
   if abs(r-.03)<=2e-5:break
   mid=(lo+hi)/2;r=ev(mid)
   if r<.03:lo=mid
   else:hi=mid
  t,r=min(trace,key=lambda x:abs(x[1]-.03));assert abs(r-.03)<=2e-5;return t*v,trace
 assert max(rho(zero).values())<1e-10
 if not (out/'setup.pt').exists():
  v,tr=cal(q*.01,'raw');R=float(v.norm());ck('setup',dict(R=R,trace=tr,clean=ce(zero)[0]))
 setup=load('setup');R=setup['R'];gen=torch.Generator().manual_seed(2026120413)
 def pgd(key,start,limit,subspace):
  p=out/(key+'.pt');r=load(key) if p.exists() else dict(v=unit(start)*R,best=unit(start)*R,bc=-1e30,step=0,history=[])
  for i in range(r['step'],limit+1):
   v=r['v'];c,g=ce(v,True)
   if c>r['bc']:r['bc']=c;r['best']=v.clone()
   if i%10==0 or i==limit:r['history'].append((i,c,r['bc']));print(name,key,i,c,r['bc'],flush=True)
   if i<limit:
    if subspace:g=q*q.dot(g)
    v=v+.05*R*unit(g);v=v*min(1.,R/max(float(v.norm()),1e-30));r['v']=v
   r['step']=i+1;ck(key,r)
  return r
 results={}
 for mode in ('S1','Full'):
  starts=[q,-q]+[(q*float(torch.randn((),generator=gen)) if mode=='S1' else torch.randn(d,generator=gen).cuda()) for _ in range(3)]
  runs=[pgd(mode+str(i),v,200,mode=='S1') for i,v in enumerate(starts)];i=max(range(5),key=lambda i:runs[i]['bc']);r=pgd(mode+str(i),starts[i],800,mode=='S1');v=r['best'];entry={'winner':i,'CE_A':r['bc'],'L2':float(v.norm()),'rho':rho(v),'history':r['history']}
  for metric in ('raw','centered'):
   w,tr=cal(v,metric);ck(mode+'_'+metric,dict(vector=w,trace=tr));entry[metric]=dict(CE_A=ce(w)[0],rho=rho(w),L2=float(w.norm()))
  results[mode]=entry;save(mode,entry)
 save('summary',dict(status='COMPLETE_EXPLORATORY',identity=identity,setup=setup,results=results))

if __name__=='__main__':
 slot=int(sys.argv[1]);names=I.MODELS;priority={2:[1,5],5:[6,7],6:[8],1:[2],7:[9],4:[4],3:[3],8:[10]}[slot];order=list(dict.fromkeys(priority+list(range(len(names)))))
 for i in order:
  name=names[i]
  if name in APE_NAMES and slot!=2:continue
  out=D/'results'/name;out.mkdir(parents=True,exist_ok=True)
  with (out/'lock').open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if (out/'summary.json').exists():continue
   print('START',name,flush=True)
   try:run(name,out)
   except Exception as e:
    I.save(out/'summary.json',dict(status='REVIEW',error=repr(e),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
   torch.cuda.empty_cache()
