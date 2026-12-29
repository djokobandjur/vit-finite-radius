#!/usr/bin/env python3
"""E5-B production runner: source-pinned, checkpointed and stage-gated.

To resume an interrupted job, repeat the identical dispatch command. A different H200,
hostname or UID does not enter the checkpoint identity. Results are never overwritten.
"""
from __future__ import annotations
import argparse,os,sys,time,traceback,uuid
from pathlib import Path
from core import HERE,ROOT,OUT,Checkpoints,sha,read,save_json

def rows_for_stage(stage,argument,manifest):
 if stage=='main':
  rows=read(HERE/'source/E6_candidate_v1.json')
  assert len(rows)==1024
 else:
  argument=argument or str(HERE/'source/E3_pilot_256.json')
  assert Path(argument).is_file(),'Pin original E3 images with e3_source.py before pilot'
  p=Path(argument)
  assert p.is_file(),('E3 manifest missing',p)
  obj=read(p)
  # Explicit E3 designation in the archived manifest, not inferred from file count.
  if isinstance(obj,dict):
   assert 'E3' in obj,('Expected named E3 split',p)
   rows=obj['E3'][:256]
  else:
   assert 'E3' in p.name,('E3 provenance not demonstrated',p)
   rows=obj[:256]
  assert len(rows)==256
 used=set()
 for r in rows:
  rel=Path(r['path']);assert not rel.is_absolute() and '..' not in rel.parts
  assert r['path'] not in used;used.add(r['path'])
  if 'label' not in r:r['label']=manifest['class_to_idx'][rel.parent.name]
  assert r['label']==manifest['class_to_idx'][rel.parent.name]
  r.setdefault('image_id',rel.stem)
 assert not {r['path'] for r in rows}&{x['path'] for x in manifest['splits']['A']+manifest['splits']['C']},'Pilot data overlaps A/C development images'
 return rows

def tensor_save(file,v):
 import torch
 path=Path(file);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():return sha(path)
 tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  with tmp.open('xb') as f:torch.save(v.detach().cpu(),f);f.flush();os.fsync(f.fileno())
  os.chmod(tmp,0o664);os.replace(tmp,path)
 finally:tmp.unlink(missing_ok=True)
 return sha(path)

def model_preflight(op,model,tf,A,expected):
 import torch
 x,y=next(iter(A))
 with torch.no_grad():
  z=model(x);zero=op.f(op.zero,x)
 assert z.shape==zero.shape==(len(y),1000) and torch.equal(z,zero),('zero perturbation is not functionally identical',float((z-zero).abs().max()))
 if expected[0]>0:assert len(op.keys)==expected[0] and op.d==expected[1]
 return dict(layers=len(op.keys),dimension=op.d,keys=op.keys,zero_logit_error=0.)


def export_spectrum(spectrum):
 import copy, math
 out = copy.deepcopy(spectrum)
 history = out.get('history', [])
 if history:
  drift = history[0].get('drift')
  if isinstance(drift, float) and drift == math.inf:
   history[0]['drift'] = None
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['pilot','main']);ap.add_argument('--model',required=True);ap.add_argument('--group',required=True,choices=['qkv','mlp']);ap.add_argument('--factor',type=float,default=1.);ap.add_argument('--pilot-images');ap.add_argument('--extend',action='store_true')
 args=ap.parse_args()
 assert args.factor in (1.,.5,.25) and (not args.extend or args.stage=='pilot')
 spec=read(HERE/'spec.json')
 assert args.model in spec['pilot_models' if args.stage=='pilot' else 'main_models']
 assert sha(HERE/'analysis/e5b_analysis.py')==spec['analysis_sha256']
 assert sha(HERE/'source/A_C_samples.json')==spec['A_C_samples_sha256']
 assert sha(HERE/'source/E6_candidate_v1.json')==spec['E6_manifest_sha256']
 man=read(HERE/'source/A_C_samples.json')
 assert len(man['splits']['A'])==1280 and len(man['splits']['C'])==256
 resolved_pilot=args.pilot_images or str(HERE/'source/E3_pilot_256.json')
 rows=rows_for_stage(args.stage,resolved_pilot,man)
 images_hash=sha(HERE/'source/E6_candidate_v1.json') if args.stage=='main' else sha(resolved_pilot)
 # Runtime code digest binds all future resumes to the same implementation.
 code=[HERE/x for x in ('runtime.py','tasks.py','evaluation.py','model_sources.py','run.py','core.py')]
 from core import files_digest
 ident=dict(extend=args.extend,stage=args.stage,model=args.model,group=args.group,factor=args.factor,spec=sha(HERE/'spec.json'),code=files_digest(code),images=images_hash,weights=spec['models'][args.model]['sha256'])
 suffix='' if args.factor==1. else '_factor'+str(args.factor)
 if args.extend:suffix+='_steps400'
 d=OUT/args.stage/(args.model+'_'+args.group+suffix);d.mkdir(parents=True,exist_ok=True)
 store=Checkpoints(d,ident);start=time.monotonic()
 result=d/'result.json'
 attempt_main=int(os.environ.get('E5B_ATTEMPT','1'))
 if args.stage=='main':result=d/f'attempt{attempt_main}.json'
 if result.is_file() and read(result)['status'] in ('EVAL_PASS','AUDIT_EXCLUDED'):
  assert read(result)['identity']==ident, 'Existing result identity mismatch'
  print('PRESERVED',result,flush=True);return 0
 try:
  import torch
  from runtime import load_model,build_space,Batches,ce,StreamCalibration
  from tasks import initialize,spectral,radius,optimize,calibrations,continue400
  from evaluation import evaluate_pair
  torch,timm=__import__('runtime').initialize()
  model,tf=load_model(args.model,spec['models'][args.model])
  A=Batches(man['splits']['A'],tf,batch=spec['batch'])
  C=Batches(man['splits']['C'],tf,batch=spec['batch'])
  # QKV separate-bias correction MUST preserve the clean forward numerically.
  x,y=next(iter(A))
  with torch.no_grad():original_logits=model(x).detach().clone()
  op=build_space(model,args.group,spec['models'][args.model]['groups'][args.group])
  with torch.no_grad():modified_logits=model(x)
  assert torch.allclose(original_logits,modified_logits,atol=1e-12,rtol=1e-12),('QKV hook-enabling patch changed logits',float((original_logits-modified_logits).abs().max()))
  proof=model_preflight(op,model,tf,A,spec['models'][args.model]['groups'][args.group])
  st=store.load()
  if st is None and args.extend:
   base_ident=dict(ident,extend=False)
   base_suffix='' if args.factor==1. else '_factor'+str(args.factor)
   base_dir=OUT/args.stage/(args.model+'_'+args.group+base_suffix)
   prev=Checkpoints(base_dir,base_ident).load()
   assert prev is not None and prev['stage']=='done' and prev['pgd'].get('best_200') is not None, 'Cannot extend a missing or unfinished pilot result'
   st=dict(prev,stage='pgd400')
   # A cloned state must have a new monotonic generation in its own slots.
   st.pop('generation',None);st.pop('identity',None);store.save(st)
  if st is None:
   st=initialize(op,spec['seed']+sum(map(ord,args.model+'_'+args.group)))
   st.update(name=args.model,group=args.group,stage_name=args.stage,seconds=0.,checkpoint_sha256=spec['models'][args.model]['sha256'])
   store.save(st)
  else:
   print('RESUMED',args.model,args.group,'from generation',st['generation'],'stage',st['stage'],flush=True)
  base_seconds=float(st.get('seconds',0.))
  def save(state):
   # Tensors are serialised into the two alternating verified slots on Lustre.
   state['seconds']=base_seconds+time.monotonic()-start
   generation=store.save(state)
   save_json(d/'progress.json',dict(stage=state['stage'],generation=generation,seconds=state['seconds'],power_steps=len(state.get('power',{}).get('history',[])),pgd_restart=state.get('pgd',{}).get('restart',0),pgd_step=state.get('pgd',{}).get('step',0)))
  if st['stage']=='spectral':spectral(op,A,st,save)
  if st['stage']=='radius':radius(op,A,C,st,save,factor=args.factor)
  if st['stage']=='pgd':
   max_winner=spec['winner_steps']
   if args.stage=='main':
    gate=read(OUT/'gates.json')[args.group]
    assert gate['DECISION']=='go' and float(gate['factor'])==args.factor
    max_winner=int(gate['steps'])
   optimize(op,A,st,save,seed=spec['seed']+sum(map(ord,args.model)),max_winner=max_winner)
  if st['stage']=='pgd400':continue400(op,A,st,save)
  if st['stage']=='calibration':calibrations(op,C,st,save,factor=args.factor)
  if st['stage'] not in ('ready','evaluating','done'):
   raise RuntimeError(f'Not ready for independent evaluation: {st["stage"]}')
  meta={}
  for kind in ('S1','Full'):
   file=d/(kind+'.pt');h=tensor_save(file,st[kind])
   v=torch.load(file,weights_only=True,map_location='cpu')
   assert v.shape==(op.d,) and torch.equal(v,st[kind]),('Persisted vector mismatch',file)
   meta[kind]=h
  save_json(d/'rays.json',dict(model=args.model,group=args.group,factor=args.factor,sha256=meta,spec_identity=ident,dimension=op.d,layers=len(op.keys),checkpoint=spec['models'][args.model]['sha256'],calibration=st['calibration'],clean_dev_ce=st['clean_A_CE'],R=st['R'],best_100=st['pgd']['best_100'],best_200=st['pgd']['best_200'],second_100=st['pgd']['second_100'],best_400=st['pgd'].get('best_400'),spectrum=export_spectrum(st['spectrum']),A_CE={},seconds=st['seconds']))
  # Record A1280 mean CE of each calibrated ray for gate 1.
  record=read(d/'rays.json')
  for cal in ('layer','output'):
   for kind in ('S1','Full'):
    value=ce(op,st[kind].to('cuda')*st['calibration'][f'{kind}_{cal}']['alpha'],A)[0]
    record['A_CE'][f'{kind}_{cal}']=value
  save_json(d/'rays.json',record)
  st['stage']='evaluating';save(st)
  from evaluation import audit_counts
  for attempt in ((attempt_main,) if args.stage=='main' else (1,2)):
   evaldir=d/('cases' if attempt==1 else 'cases_retry');evaldir.mkdir(parents=True,exist_ok=True)
   for index,r in enumerate(rows):
    for cal in ('layer','output'):
     f=evaldir/f'{index:04d}_{cal}.json'
     if f.is_file():
      old=read(f);assert old['identity']==ident and len(old['rows'])==2 and old['path']==r['path']
      continue
     measured=evaluate_pair(op,tf,r,st,cal,audit=(index%50==0))
     save_json(f,dict(identity=ident,path=r['path'],rows=measured))
     if (index*2+int(cal=='output'))%25==0:print('EVAL',args.model,args.group,index,cal,flush=True)
   failed,total=audit_counts(evaldir,len(rows))
   save_json(d/f'audit_attempt{attempt}.json',dict(failed=failed,total=total))
   if args.stage=='main' or failed*10<=total:break
  else:
   save_json(result,dict(status='AUDIT_EXCLUDED',identity=ident,model=args.model,group=args.group,failed=failed,total=total))
   op.close();return 0
  st['stage']='done';save(st)
  save_json(result,dict(status='EVAL_PASS',cases_dir=evaldir.name,identity=ident,model=args.model,group=args.group,images=len(rows),contrasts=2*len(rows),rays=4*len(rows),seconds=st['seconds'],stage=args.stage))
  op.close();print(args.model,args.group,'EVAL_PASS',flush=True)
  return 0
 except Exception:
  error=traceback.format_exc();print(error,flush=True)
  # Preserve BOTH existing checkpoint slots. Failures may be retried with same command.
  save_json(d/'last_error.json',dict(status='FAILED_RECOVERABLE',traceback=error,time=time.time(),stage=args.stage,identity=ident))
  return 1
if __name__=='__main__':sys.exit(main())
