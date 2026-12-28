import pathlib,sys,json,hashlib,os,fcntl,traceback
import torch,timm
from timm.data import resolve_model_data_config,create_transform
from safetensors.torch import load_file
from torch.func import functional_call
from PIL import Image
D=pathlib.Path(__file__).resolve().parent
O=D.parent
BASE=pathlib.Path(os.environ['FR_LEGACY_NOTEBOOKS'])
ROOT=pathlib.Path(os.environ['FR_PUBLIC_MODELS'])
MAN=O/'G1K2_H4_GFD_v1/gpu4/result/samples.json'
DATA=pathlib.Path(os.environ['FR_IMAGENET_VAL'])
MODELS=['vit_medium_patch16_rope_reg1_gap_256.sbb_in1k','vit_medium_patch16_reg1_gap_256.sbb_in1k','vit_base_patch16_rope_reg1_gap_256.sbb_in1k','vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k','vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k','vit_betwixt_patch16_reg4_gap_256.sbb_in1k','vit_relpos_medium_patch16_224.sw_in1k','vit_relpos_base_patch16_224.sw_in1k','swinv2_tiny_window8_256.ms_in1k','beit_base_patch16_224.in22k_ft_in22k_in1k','beitv2_base_patch16_224.in1k_ft_in1k']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2,allow_nan=False));os.replace(t,p)
def run(name):
 p=ROOT/name
 if not p.exists() and 'betwixt' in name and 'rope' in name:p=ROOT/name[:-1]
 cp=p/'model.safetensors'
 if not cp.exists():cp=p/'pytorch_model.bin'
 assert cp.exists(),str(cp)
 state=load_file(str(cp)) if cp.suffix=='.safetensors' else torch.load(cp,map_location='cpu',weights_only=True)
 m=timm.create_model(name,pretrained=False).eval().requires_grad_(False)
 # Never silently discard checkpoint keys.
 m.load_state_dict(state,strict=True);del state
 m=m.cuda();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 for mod in m.modules():
  if hasattr(mod,'fused_attn'):mod.fused_attn=False
 assert sha(MAN)=='2118e1f6588131fd7a071e14d7967eee618469270c478eaf663764c3a54fd7a6'
 man=json.loads(MAN.read_text());row=man['splits']['A'][0];tf=create_transform(**resolve_model_data_config(m),is_training=False)
 with Image.open(DATA/row['path']) as im:x=tf(im.convert('RGB')).unsqueeze(0).cuda()
 with torch.no_grad():z=m(x)
 assert z.shape==(1,1000) and torch.isfinite(z).all()
 r=dict(model=name,checkpoint_sha256=sha(cp),manifest_sha256=sha(MAN),torch=str(torch.__version__),timm=timm.__version__,data_config=resolve_model_data_config(m),clean_ce=float(torch.nn.functional.cross_entropy(z,torch.tensor([row['label']],device='cuda'))),parameters={n:list(v.shape) for n,v in m.named_parameters() if any(k in n for k in ('pos_embed','relative_position','cpb_mlp','rel_pos'))},buffers={n:list(v.shape) for n,v in m.named_buffers() if any(k in n for k in ('rope','relative_position','pos_embed'))},status='INVENTORY_PASS')
 # Direct additive APE operator: independent directional derivative checks.
 if 'rope' not in name and 'relpos' not in name and name.startswith('vit_'):
  m.double();x=x.double();base=dict(m.named_parameters())['pos_embed'];g=torch.Generator().manual_seed(331);v=torch.randn(base.shape,generator=g,dtype=torch.float64).cuda();v=v/v.norm();t=torch.zeros((),device='cuda',dtype=torch.float64);one=torch.ones_like(t)
  f=lambda a:functional_call(m,{'pos_embed':base+a*v},(x,),strict=False)
  with torch.no_grad():zero=float((f(t)-m(x)).abs().max());replay=float((f(t)-z.double()).abs().max())
  zz,j=torch.autograd.functional.jvp(f,t,one);fd=(f(t+.001)-f(t-.001))/.002;err=float((fd-j).norm()/j.norm().clamp_min(1e-12));y=torch.tensor([row['label']],device='cuda');p=zz.softmax(-1);g=p-torch.nn.functional.one_hot(y,1000);G=(p*j.square()).sum()-(p*j).sum().square();_,R=torch.autograd.functional.hvp(lambda a:(f(a)*g.detach()).sum(),t,one);_,H=torch.autograd.functional.hvp(lambda a:torch.nn.functional.cross_entropy(f(a),y),t,one)
  closure=float(abs(H-G-R));r.update(dimension=base.numel(),zero_error=zero,fp32_fp64=replay,jvp_fd_relative=err,G=float(G),R=float(R),H=float(H),closure=closure,status='APE_OPERATOR_PASS' if zero<1e-10 and replay<.005 and err<.01 and closure<max(1e-6,.005*float(abs(H))) else 'REVIEW')
 return r
if __name__=='__main__':
 out=D/'results';out.mkdir(exist_ok=True)
 for name in MODELS:
  p=out/name;p.mkdir(exist_ok=True)
  with (p/'lock').open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if (p/'summary.json').exists():continue
   print('START',name,flush=True)
   try:r=run(name)
   except Exception as e:r=dict(model=name,status='REVIEW',error=repr(e),traceback=traceback.format_exc())
   save(p/'summary.json',r);print(name,r['status'],flush=True);torch.cuda.empty_cache()
