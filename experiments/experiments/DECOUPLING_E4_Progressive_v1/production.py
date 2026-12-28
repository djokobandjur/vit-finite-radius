import argparse, hashlib, json, os, sys, time, fcntl, subprocess, shutil, uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
CAND=HERE/'output/candidate.json'; MAN=HERE/'E4_candidate_v1.json'
KNOWN=['vit_medium_patch16_rope_reg1_gap_256.sbb_in1k','vit_medium_patch16_reg1_gap_256.sbb_in1k','vit_base_patch16_rope_reg1_gap_256.sbb_in1k','vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k','vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k','vit_betwixt_patch16_reg4_gap_256.sbb_in1k','vit_relpos_medium_patch16_224.sw_in1k','vit_relpos_base_patch16_224.sw_in1k','swinv2_tiny_window8_256.ms_in1k','beit_base_patch16_224.in22k_ft_in22k_in1k','beitv2_base_patch16_224.in1k_ft_in1k']
NEW=['vit_small_patch16_224.augreg_in1k','vit_large_patch16_224.augreg_in21k_ft_in1k','vit_relpos_small_patch16_224.sw_in1k','swin_tiny_patch4_window7_224.ms_in1k','rope_axial_deit_small_patch16_LS','rope_mixed_deit_base_patch16_LS']
MODELS=NEW+KNOWN
PINS=['c20a91d93f4757b0f581519f21ad91a875cf041764873a7a5bccc8e36f360dbf','109390825a5bada2864f1b74445a63d29c51ef079c349644bc98996c452f6cf1','9f654e79425b7e5c2d578b2a28efe5c202c6f61a1660cbb619bc94f6e46da25e','fb01861f793143135fa0d6cd97b1631e4b33eaa3ee162bbea9e62de1c76ebac1','baf490724098cbb1831cf9df7bb43dc0e49af03bd30226fb77a8b5e253987016','207849ddddb31b66ea0fd5d5b05a3b16ca1b4a470b7d97391a8a8eafdd824aee']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def atomic(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('x') as f:json.dump(obj,f,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def source(root,m):
 if m in NEW:
  s=NEW.index(m)+1;return root/f'DECOUPLING_P6_E4_Batch{3 if s in (2,4) else 5:02d}_results'/f'slot{s}'
 return root/('P4R_Continuation' if m in (KNOWN[3],KNOWN[4]) else 'DECOUPLING_P4_NIGHT_v2')/'results'/m
def pins(root,m):
 s=source(root,m);identity=read(s/'identity.json');summary=read(s/'summary.json');assert identity['model']==m and summary['status']=='COMPLETE_EXPLORATORY'
 out={'identity':sha(s/'identity.json'),'summary':sha(s/'summary.json')}
 for mode in ('S1','Full'):
  for metric in ('raw','centered'):
   k=mode+'_'+metric;out[k]=sha(s/(k+'.pt'));assert abs(summary['results'][mode][metric]['rho'][metric]-.03)<=2e-5
 if m in NEW:assert identity['checkpoint']==PINS[NEW.index(m)]
 else:
  old=read(root/'DECOUPLING_P42_E2_Frozen_11Checkpoint_v1/results'/m/'full/0000_raw.json')
  for k in ('S1_raw','S1_centered','Full_raw','Full_centered'):assert out[k]==old['pins'][k]
 return out
class Ray:
 def __init__(self,op,x,v,folder):self.op,self.x,self.v,self.folder=op,x,v,folder
 def __call__(self,t):
  assert 0<=float(t)<=1
  if not (self.folder/'01_early.json').exists():assert float(t)<=.5
  return self.op.f(t*self.v,self.x)
def setup(root,m):
 import torch
 sys.path.insert(0,str(root/'DECOUPLING_P4_NIGHT_v2'))
 import inventory as I
 from timm.data import create_transform,resolve_model_data_config
 assert torch.cuda.is_available() and str(torch.__version__)=='2.8.0a0+5228986c39.nv25.06' and I.timm.__version__=='1.0.19'
 assert Path(I.timm.__file__).resolve().is_relative_to(root/'DECOUPLING_P6_runtime_v0_2/timm_1_0_19')
 torch.manual_seed(331);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 s=source(root,m);identity=read(s/'identity.json')
 if m in KNOWN:
  sys.path.insert(0,str(root/'DECOUPLING_P42_E2_Frozen_11Checkpoint_v1'));import evaluate_e2 as E
  model,op,tf,data,ce,rho,zero=E.setup(m,s);del data,ce,rho,zero
 elif m in NEW[4:]:
  from naver_operator import load_model
  model,op,pin=load_model(m);assert pin==identity['checkpoint'];tf=create_transform(**resolve_model_data_config(model),is_training=False)
 else:
  from new_operator_source import Operator
  cp=I.ROOT/m/'model.safetensors';assert sha(cp)==identity['checkpoint'];model=I.timm.create_model(m,pretrained=False).eval().requires_grad_(False);state=I.load_file(str(cp));buffers=dict(model.named_buffers())
  for k in set(state)-set(model.state_dict()):
   assert k.endswith(('.relative_position_index','.attn_mask')) and k in buffers and torch.equal(state[k],buffers[k]);del state[k]
  model.load_state_dict(state,strict=True);del state;model.cuda();tf=create_transform(**resolve_model_data_config(model),is_training=False)
  for a in model.modules():
   if hasattr(a,'fused_attn'):a.fused_attn=False
  op=Operator(model,m)
 assert op.d==identity['dimension'];model.double();vectors={}
 for mode in ('S1','Full'):
  for metric in ('raw','centered'):
   k=mode+'_'+metric;v=torch.load(s/(k+'.pt'),map_location='cuda',weights_only=True)['vector'].double();assert v.numel()==op.d and torch.isfinite(v).all();vectors[k]=v
 return model,op,tf,vectors,I.DATA

def rows(root,phase):
 if phase=='pilot':
  p=root/'DECOUPLING_P3_6_v1/heldout.json';assert sha(p)=='c980da128692ab08cbacad92fc33faa743ea75ecef81d20ee5d938cf51c81e3d';return read(p)['E2'],sha(p)
 data=Path(os.environ['FR_IMAGENET_VAL']);classes=sorted(p.name for p in data.iterdir() if p.is_dir());assert len(classes)==1000
 held=root/'DECOUPLING_P3_6_v1/heldout.json';assert sha(held)=='c980da128692ab08cbacad92fc33faa743ea75ecef81d20ee5d938cf51c81e3d'
 for x in read(held)['E2']:assert classes.index(x['path'].split('/')[0])==x['label']
 r=read(MAN);assert len(r)==1024 and len({x['sha256'] for x in r})==1024 and len({x['path'] for x in r})==1024
 for x in r:x['label']=classes.index(x['wnid']);assert x['path'].split('/')[0]==x['wnid']
 return r,sha(MAN)
def case(root,out,phase,m,i,metric,ctx,r,mhash,mpins):
 import torch,stages,trace_engine
 from PIL import Image
 model,op,tf,vectors,data=ctx;row=r[i];dest=out/m/f'{i:04d}_{metric}'
 dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():
  a=read(dest/'result.json');assert a['pins']==mpins and a['manifest']==mhash and all(sha(dest/k)==v for k,v in a['receipts'].items());return
 if phase=='E4':assert sha(data/row['path'])==row['sha256']
 with Image.open(data/row['path']) as im:x=tf(im.convert('RGB')).unsqueeze(0).cuda().double()
 y=torch.tensor([row['label']],device='cuda');tmp=dest.with_name(dest.name+'.work.'+uuid.uuid4().hex);start=time.monotonic()
 fs=[Ray(op,x,vectors[k+'_'+metric],tmp) for k in ('S1','Full')]
 stages.run_case(tmp,dict(model=m,image_id=row['path'],metric=metric,manifest_sha256=mhash),fs,y,CAND,sha(CAND),engine=trace_engine)
 a,b,c=[read(tmp/k) for k in ('01_early.json','02_B.json','03_reference.json')];assert b['previous']==sha(tmp/'01_early.json') and c['previous']==sha(tmp/'02_B.json')
 if phase=='pilot' and m in KNOWN:
  old=read(root/'DECOUPLING_P42_E2_Frozen_11Checkpoint_v1/results'/m/'full'/f'{i:04d}_{metric}.json');assert old['status']=='PASS' and old['path']==row['path'];assert c['Y']==old['truth'];ob=next(x for x in old['results'] if x['method']=='Adaptive-B');assert all(b['B'][k]==ob[k] for k in ('accepted','pred','n','counts'))
  for u,v in [(c,old),(b['B'],ob)]:
   for k in ('P','D'):assert abs(u[k]-v[k])<=1e-8+1e-5*max(abs(u[k]),abs(v[k]))
 status='PASS' if all(x['status']=='PASS' for x in c['refs']) else 'REVIEW'
 atomic(tmp/'result.json',dict(status=status,phase=phase,model=m,index=i,metric=metric,manifest=mhash,pins=mpins,seconds=time.monotonic()-start,e_num=b['B']['P']-c['P'],e_struct=c['P']-c['D'],receipts={k:sha(tmp/k) for k in ('01_early.json','02_B.json','03_reference.json')}));os.rename(tmp,dest);print(m,i,metric,status,flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','worker','block','summary']);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=['pilot','E4'],default='pilot');p.add_argument('--model');p.add_argument('--lo',type=int,default=0);p.add_argument('--hi',type=int,default=2);a=p.parse_args();root=a.root;out=a.out;out.mkdir(parents=True,exist_ok=True)
 assert sha(CAND)=='252d62b5c153ca2a604bd65a509d7a318619e181d25f7539dcfeb17e6a165ecd' and sha(MAN)=='1b4566b8ed3b712a7326b15f574d399b1f090dd8f0585daa08fc377e7954d3ae'
 models=[KNOWN[0],KNOWN[7],KNOWN[8],KNOWN[9]] if a.phase=='pilot' else MODELS
 r,mhash=rows(root,a.phase);frozen=out/'frozen.json'
 if a.action=='freeze':
  obj=dict(phase=a.phase,manifest=mhash,candidate=sha(CAND),models={m:pins(root,m) for m in models},code={p.name:sha(p) for p in HERE.glob('*.py')})
  if frozen.exists():assert read(frozen)==obj
  else:atomic(frozen,obj)
  print('FROZEN',len(models));return
 lock=read(frozen);assert lock['phase']==a.phase and lock['manifest']==mhash and lock['candidate']==sha(CAND) and lock['code']=={p.name:sha(p) for p in HERE.glob('*.py')}
 if a.action=='summary':
  from collections import Counter
  print(Counter(read(p)['status'] for p in out.glob('*/*/result.json')));return
 if a.action=='block':
  assert pins(root,a.model)==lock['models'][a.model];ctx=setup(root,a.model)
  for i in range(a.lo,a.hi):
   for metric in ('raw','centered'):case(root,out,a.phase,a.model,i,metric,ctx,r,mhash,lock['models'][a.model])
  return
 # block-level locks; one subprocess per checkpoint/block, no concurrent operator in a process
 size=2 if a.phase=='pilot' else 32;limit=2 if a.phase=='pilot' else 1024
 for lo in range(0,limit,size):
  for m in models:
   hi=min(lo+size,limit);d=out/'locks';d.mkdir(exist_ok=True);k=d/f'{m}.{lo}'
   with k.open('a') as f:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if all((out/m/f'{i:04d}_{metric}'/'result.json').exists() for i in range(lo,hi) for metric in ('raw','centered')):continue
    subprocess.run([sys.executable,str(__file__),'block','--root',str(root),'--out',str(out),'--phase',a.phase,'--model',m,'--lo',str(lo),'--hi',str(hi)],check=True)
if __name__=='__main__':main()
