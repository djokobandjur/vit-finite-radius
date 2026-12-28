#!/usr/bin/env python3
"""Read-only FMLE preflight. No GPU job or evaluation is launched."""
import argparse,os,sys
from pathlib import Path
from core import HERE,ROOT,OUT,sha,read

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','main'],default='pilot');p.add_argument('--pilot-images');p.add_argument('--numerical',action='store_true');a=p.parse_args()
 src=read(HERE/'spec.json');man=read(HERE/'source/A_C_samples.json')
 assert HERE.parent.resolve()==ROOT.resolve(),('Install to expected root',HERE.parent,ROOT)
 assert sha(HERE/'analysis/e5b_analysis.py')==src['analysis_sha256']
 assert sha(HERE/'source/A_C_samples.json')==src['A_C_samples_sha256']
 assert sha(HERE/'source/E6_candidate_v1.json')==src['E6_manifest_sha256']
 assert (ROOT/'G1K2_NR_PILOT_v1/runtime_new').exists() and (ROOT/'DECOUPLING_P43_E2_Bridge_v1/worker.py').exists()
 expected=src['pilot_models' if a.stage=='pilot' else 'main_models']
 if a.stage=='pilot':
  path=a.pilot_images or str(HERE/'source/E3_pilot_256.json')
  assert Path(path).exists(),('Need original E3 list; use e3_source.py to pin',path)
  from run import rows_for_stage
  assert len(rows_for_stage('pilot',path,man))==256
 else:
  assert (OUT/'gates.json').exists(),'Gates must be analysed before main'
  x=read(OUT/'gates.json')
  assert any(x[g]['DECISION']=='go' for g in ('qkv','mlp'))
  assert len(read(HERE/'source/E6_candidate_v1.json'))==1024
 print('SOURCE AND STAGE PASS',a.stage,'models',len(expected))
 import torch
 from runtime import initialize,load_model,build_space
 from PIL import Image
 torch,timm=initialize()
 for name in expected:
  if name=='dinov2_small_reg4':
   print('DINO2 requires historical pinned head source on FMLE; checking live below')
  model,tf=load_model(name,src['models'][name])
  for group in ('qkv','mlp'):
   if a.numerical:
    import torch
    from runtime import Batches,ce,ggn
    from evaluation import measure
    b=Batches(man['splits']['A'][:2],tf,batch=2)
    x,y=next(iter(b))
    with torch.no_grad():before=model(x).clone()
   op=build_space(model,group,src['models'][name]['groups'][group])
   if a.numerical:
    with torch.no_grad():after=model(x)
    assert torch.allclose(before,after,atol=1e-12,rtol=1e-12),'QKV patched model changed its clean logits'
    loss,g=ce(op,op.zero,b,True)
    assert torch.isfinite(g).all() and g.norm()>0
    vec=torch.randn_like(op.zero);vec=vec/vec.norm()
    curvature=ggn(op,vec,b)
    assert torch.isfinite(curvature).all() and float(curvature@vec)>=-1e-8
    result=measure(op,.001*vec,x[:1],y[:1],audit=True)
    assert result['audit']=='PASS',('JVP/FD mismatch',name,group,result)
    print('FP64_JVP_VJP_FD_AND_GGN_PASS',name,group,'loss',loss,flush=True)
   op.close()
   print('CHECKPOINT_AND_GROUP_PASS',name,group,src['models'][name]['groups'][group],flush=True)
  del model
 print('E5B_PRODUCTION_PREFLIGHT_PASS',a.stage,flush=True)
if __name__=='__main__':main()
