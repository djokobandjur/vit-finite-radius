import os,sys,time,subprocess,hashlib,tarfile
from core import *
S=read(HERE/'spec.json'); groups=('qkv','mlp'); models=S['main_models']; codefiles=('runtime.py','tasks.py','evaluation.py','model_sources.py','run.py','core.py')
def folder(m,g):return OUT/'main'/f'{m}_{g}_factor0.25'
def identity(m,g):return dict(extend=False,stage='main',model=m,group=g,factor=.25,spec=sha(HERE/'spec.json'),code=files_digest([HERE/x for x in codefiles]),images=sha(HERE/'source/E6_candidate_v1.json'),weights=S['models'][m]['sha256'])
def seed(m,g,d):
 import torch
 ident=identity(m,g); store=Checkpoints(d,ident)
 if store.load() is not None:return
 report=read(ROOT/'DECOUPLING_E5B_Full_Production_Preparation_v1.0_results/preparation.json'); entries=[x for x in report['jobs'] if (x['model'],x['group'])==(m,g)];assert len(entries)==1
 e=entries[0];assert e['status']=='PASS';src=Path(e['source']);oldid=e['identity'];assert oldid['weights']==ident['weights'] and oldid['spec']==ident['spec']
 with job_lock(src) as mine:
  assert mine;old=Checkpoints(src,oldid).load();assert old is not None
  q=old['q'];sp=old['spectrum'];h=sp['history'];assert q.dtype==torch.float64 and q.shape==(S['models'][m]['groups'][g][1],) and torch.isfinite(q).all() and abs(float(q.norm())-1)<1e-8
  assert hashlib.sha256(q.contiguous().numpy().tobytes()).hexdigest()==e['q_sha256_raw'];assert sp['converged'] and sp['residual']<=1e-3 and len(h)>=3 and all(0<=x['residual']<=1e-3 and 0<=x['drift']<=1e-4 for x in h[-3:])
  store.save(dict(stage='radius',q=q,power=dict(q=q,history=h),spectrum=sp,calibration={},pgd={},elapsed=0.,created=time.time(),name=m,group=g,stage_name='main',seconds=0.,checkpoint_sha256=ident['weights']))
def decision(m,a):
 ds=[folder(m,g) for g in groups];ps=[d/f'attempt{a}.json' for d in ds]
 if not all(p.exists() for p in ps):return None
 rs=[read(p) for p in ps];assert all(r['identity']==identity(m,g) and r['status']=='EVAL_PASS' for r,g in zip(rs,groups))
 counts=[read(d/f'audit_attempt{a}.json') for d in ds];total=sum(x['total'] for x in counts);fail=sum(x['failed'] for x in counts);assert total==168
 return fail*10<=total,rs,fail,total
def finalize_model(m):
 with job_lock(OUT/'decisions'/m) as mine:
  if not mine:return
  first=decision(m,1)
  if first is None:return
  a=1 if first[0] else 2; final=first if a==1 else decision(m,2)
  if final is None:return
  ok,rs,fail,total=final
  for g,r in zip(groups,rs):save_json(folder(m,g)/'result.json',dict(r,status='EVAL_PASS' if ok else 'AUDIT_EXCLUDED',model_audit_attempt=a,model_audit_failed=fail,model_audit_total=total))
  save_json(OUT/'decisions'/m/'final.json',dict(status='PASS' if ok else 'AUDIT_EXCLUDED',attempt=a,failed=fail,total=total))
def work():
 assert all(x['DECISION']=='go' and x['factor']==.25 and x['steps']==200 for x in read(HERE/'gates.json').values());save_json(OUT/'gates.json',read(HERE/'gates.json'))
 while True:
  for m in models:finalize_model(m)
  if all((OUT/'decisions'/m/'final.json').exists() for m in models):break
  worked=False
  for m in models:
   if (OUT/'decisions'/m/'final.json').exists():continue
   first=decision(m,1);a=2 if first is not None and not first[0] else 1
   for g in groups:
    d=folder(m,g)
    if (d/f'attempt{a}.json').exists() or (d/f'blocked{a}.json').exists():continue
    with job_lock(d) as mine:
     if not mine or (d/f'attempt{a}.json').exists() or (d/f'blocked{a}.json').exists():continue
     worked=True
     try:
      seed(m,g,d);env=dict(os.environ,E5B_ATTEMPT=str(a));rc=subprocess.call([sys.executable,'-B','-u',str(HERE/'run.py'),'--stage','main','--model',m,'--group',g,'--factor','0.25'],env=env,cwd=HERE)
      if rc:raise RuntimeError(f'runner exit {rc}')
     except Exception as e:save_json(d/f'blocked{a}.json',dict(error=repr(e),time=time.time()));print('BLOCKED',m,g,repr(e),flush=True)
  if not worked:
   if any(OUT.glob('main/*/blocked*.json')):print('Blocked tasks require review; other workers may still run',flush=True)
   time.sleep(30)
 with job_lock(OUT/'finalize') as mine:
  if not mine or (OUT/'finalize/complete.json').exists():return
  rc=subprocess.call([sys.executable,'-B',str(HERE/'aggregate.py'),'--stage','main'],cwd=HERE)
  if rc==0:rc=subprocess.call([sys.executable,'-B',str(HERE/'analysis/e5b_analysis.py'),'check',str(OUT/'main_export/cases.csv.gz'),str(OUT/'main_export/rays.csv')],cwd=HERE)
  save_json(OUT/'finalize/export_status.json',dict(exit=rc))
  archive=ROOT/(HERE.name+'_diagnostics.tar.gz');tmp=archive.with_suffix('.partial')
  with tarfile.open(tmp,'w:gz') as t:
   for base in (HERE,OUT):
    for p in base.rglob('*'):
     if p.is_file() and (p.suffix in ('.json','.csv','.gz','.log','.py','.sh','.md','.txt') or p.name=='SHA256SUMS'):t.add(p,arcname=str(p.relative_to(ROOT)))
  os.replace(tmp,archive);save_json(OUT/'finalize/complete.json',dict(archive=str(archive),sha256=sha(archive),export_exit=rc))
if __name__=='__main__':work()
