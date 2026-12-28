#!/usr/bin/env python3
"""Pure-CPU source, checkpoint/ray and E2 provenance preflight. No source writes."""
from pathlib import Path
import sys,os,json,hashlib,importlib.util
P=Path(__file__).resolve().parent
O=P.parent

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def verify_package():
 for path,hash_ in load(P/'PACKAGE_SHA256.json').items():
  assert sha(P/path)==hash_, ('package source differs',path)
 pins=load(P/'FROZEN_SOURCES.json')
 files={'P4_1/evaluate_shard_v13.py':O/'DECOUPLING_P4_1_Prospective_E3_v1/evaluate_shard_v13.py',
        'P4_1/numerics.py':O/'DECOUPLING_P4_1_Prospective_E3_v1/numerics.py',
        'heldout.json':O/'DECOUPLING_P3_6_v1/heldout.json',
        'development_A_C_samples':O/'G1K2_H4_GFD_v1/gpu4/result/samples.json'}
 for name,p in files.items():assert sha(p)==pins[name], (name,'frozen source changed or missing')
 # The derived numerics file is the original byte-identical P4.1 numerics.
 assert sha(P/'numerics.py')==pins['P4_1/numerics.py']
 rows=load(files['heldout.json']);assert len(rows['E2'])==len(rows['E3'])==512
 assert not ({r['path'] for r in rows['E2']}&{r['path'] for r in rows['E3']})
 assert len({r['path'] for r in rows['E2']})==512
 return rows

def source_model(name):
 if name in ('vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k','vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k'):
  return O/'P4R_Continuation/results'/name
 return O/'DECOUPLING_P4_NIGHT_v2/results'/name

def main():
 gpu=int(sys.argv[1]);phase=sys.argv[2]
 plan=load(P/'PLAN.json')
 assert phase in ('pilot','full')
 tasks=plan['assignments'][str(gpu)]
 assert len(plan['checkpoints'])==11
 assert sum((hi-lo)*2 for v in plan['assignments'].values() for _,lo,hi in v)==11264
 assert all(0<=lo<hi<=512 for v in plan['assignments'].values() for _,lo,hi in v)
 rows=verify_package()
 envs=[]
 for ix,lo,hi in tasks:
  name=plan['checkpoints'][ix]
  src=source_model(name)
  z=load(src/'identity.json')
  assert z['model']==name
  assert z['manifest']==load(P/'FROZEN_SOURCES.json')['development_A_C_samples']
  assert load(src/'preflight.json')['status']=='PASS'
  assert load(src/'summary.json')['status']=='COMPLETE_EXPLORATORY'
  assert len(z['checkpoint'])==64
  assert len(z['runner'])==64
  assert len(z['dimension'].__str__())>0
  # Check P4.1 E3 baseline result, unchanged model rays.
  base=O/'DECOUPLING_P4_1_Prospective_E3_v1/results'/name/'full'
  raw=base/'0000_raw.json'
  if not raw.is_file():raw=base/'.legacy_staging/0000_raw.json'
  assert raw.is_file(),('P4.1 original baseline missing',raw)
  d=load(raw)
  assert d['metric']=='raw' and d['status'] in ('PASS','REVIEW') and len(d['pins'])==6
  envs.append((z['timm'],z['torch']))
  print(f'MODEL PIN PASS {name} range={lo}:{hi} timm={z["timm"]} torch={z["torch"]}',flush=True)
 assert len(set(envs))==1, ('heterogeneous frozen Python runtimes in same GPU assignment',envs)
 if phase=='full':
  proof=load(P/'reports/P42_PILOT_AUDIT_PASS.json')
  assert proof['status']=='PASS' and proof['pilot_contrasts']==52
  assert proof['plan_sha256']==sha(P/'PLAN.json')
  print('PILOT AUDIT PASS confirmed before full',flush=True)
 print('P42 FROZEN PREFLIGHT PASS',gpu,phase,flush=True)
 print('RUNTIME_PIN',*envs[0],flush=True)
if __name__=='__main__':main()
