import os,sys,time,tarfile,subprocess,traceback
from pathlib import Path
from core import ROOT,HERE,read,sha,save_json,job_lock,files_digest
BASE=ROOT/'DECOUPLING_E5B_Full_Production_v1.0_results'
OUT=ROOT/(HERE.name+'_results')
S=read(HERE/'spec.json'); models=S['main_models']; groups=('qkv','mlp'); factors=(.5,1.)
def folder(f,m,g):return OUT/str(f)/'main'/(m+'_'+g+('' if f==1 else '_factor0.5'))
def source(m,g):return BASE/'main'/f'{m}_{g}_factor0.25'
def inputs(m,g):
 d=source(m,g);r=read(d/'rays.json');s=read(d/'result.json');i=s['identity']
 assert s['status']=='EVAL_PASS' and r['spec_identity']==i and i['factor']==.25 and i['model']==m and i['group']==g
 assert i['images']==sha(HERE/'source/E6_candidate_v1.json') and i['spec']==sha(HERE/'spec.json') and i['weights']==S['models'][m]['sha256']
 for k in ('S1','Full'):assert sha(d/(k+'.pt'))==r['sha256'][k]
 return r,i
def check():
 import torch
 for m in models:
  for g in groups:
   r,i=inputs(m,g)
   for k in ('S1','Full'):
    v=torch.load(source(m,g)/(k+'.pt'),weights_only=True,map_location='cpu');assert v.dtype==torch.float64 and v.shape==(r['dimension'],) and torch.isfinite(v).all() and abs(float(v.norm())-r['R'])<=1e-8*max(1,r['R'])
   print('PASS',m,g,flush=True)
 print('48 FIXED RAY INPUTS PASS',flush=True)
def run(f,m,g,a):
 import torch
 from runtime import initialize,load_model,build_space,Batches,ce
 from run import rows_for_stage,model_preflight
 from tasks import calibrations
 from evaluation import evaluate_pair,audit_counts
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 r,old=inputs(m,g);d=folder(f,m,g); ident=dict(parent=old,factor=f,sha256=r['sha256'],code=files_digest([HERE/x for x in ('amp.py','runtime.py','tasks.py','evaluation.py','model_sources.py','run.py','core.py')]))
 man=read(HERE/'source/A_C_samples.json');assert sha(HERE/'source/A_C_samples.json')==S['A_C_samples_sha256'];rows=rows_for_stage('main',None,man)
 model,tf=load_model(m,S['models'][m]);A=Batches(man['splits']['A'],tf,batch=S['batch']);C=Batches(man['splits']['C'],tf,batch=S['batch']);x,y=next(iter(A))
 with torch.no_grad():z=model(x).clone()
 op=build_space(model,g,S['models'][m]['groups'][g]);assert torch.allclose(z,model(x),atol=1e-12,rtol=1e-12);model_preflight(op,model,tf,A,S['models'][m]['groups'][g])
 st=dict(name=m,group=g,calibration={},stage='calibration');p=d/'calibration.json'
 if p.exists():
  saved=read(p);assert saved['identity']==ident;st['calibration']=saved['calibration']
 for k in ('S1','Full'):
  v=torch.load(source(m,g)/(k+'.pt'),weights_only=True,map_location='cpu');assert v.dtype==torch.float64 and v.shape==(op.d,) and torch.isfinite(v).all() and abs(float(v.norm())-r['R'])<=1e-8*max(1,r['R']);st[k]=v
 def save(s):save_json(p,dict(identity=ident,calibration=s['calibration']));save_json(d/'progress.json',dict(stage=s['stage'],count=sum(bool(v.get('done')) for v in s['calibration'].values())))
 calibrations(op,C,st,save,factor=f)
 for k,v in st['calibration'].items():assert v['done'] and abs(v['rho']-f*(.03 if k.endswith('layer') else .05))<=2e-5 and v['alpha']>0
 rec=dict(r,factor=f,calibration=st['calibration'],parent_factor=.25,identity=ident,A_CE={})
 for k in ('S1','Full'):
  for cal in ('layer','output'):rec['A_CE'][k+'_'+cal]=ce(op,st[k].cuda()*st['calibration'][k+'_'+cal]['alpha'],A)[0]
 save_json(d/'rays.json',rec);ed=d/('cases' if a==1 else 'cases_retry')
 for j,row in enumerate(rows):
  for cal in ('layer','output'):
   pth=ed/f'{j:04d}_{cal}.json'
   if pth.exists():
    v=read(pth);assert v['identity']==ident and v['path']==row['path'] and len(v['rows'])==2
   else:save_json(pth,dict(identity=ident,path=row['path'],rows=evaluate_pair(op,tf,row,st,cal,audit=j%50==0)))
  if j%10==0:save_json(d/'progress.json',dict(stage='evaluation',count=j+1,attempt=a))
 fail,total=audit_counts(ed,len(rows));assert total==84
 save_json(d/f'attempt{a}.json',dict(identity=ident,failed=fail,total=total,cases_dir=ed.name));op.close()
def finalize(f,m):
 with job_lock(OUT/str(f)/'decisions'/m) as mine:
  if not mine:return
  ds=[folder(f,m,g) for g in groups];dest=OUT/str(f)/'decisions'/m/'final.json'
  if dest.exists():return
  for a in (1,2):
   if not all((d/f'attempt{a}.json').exists() for d in ds):return
   rs=[read(d/f'attempt{a}.json') for d in ds];fail=sum(r['failed'] for r in rs);total=sum(r['total'] for r in rs);assert total==168
   if fail*10<=total or a==2:
    status='PASS' if fail*10<=total else 'AUDIT_EXCLUDED';save_json(dest,dict(status=status,attempt=a,failed=fail,total=total));return
def work():
 while True:
  worked=False
  for f in factors:
   for m in models:
    finalize(f,m);dest=OUT/str(f)/'decisions'/m/'final.json'
    if dest.exists():continue
    ds=[folder(f,m,g) for g in groups];a=2 if all((d/'attempt1.json').exists() for d in ds) else 1
    for g,d in zip(groups,ds):
     if (d/f'attempt{a}.json').exists() or (d/f'blocked{a}.json').exists():continue
     with job_lock(d) as mine:
      if not mine or (d/f'attempt{a}.json').exists() or (d/f'blocked{a}.json').exists():continue
      worked=True;rc=subprocess.call([sys.executable,'-B','-u',__file__,'run',str(f),m,g,str(a)])
      if rc:save_json(d/f'blocked{a}.json',dict(exit=rc))
  if all((OUT/str(f)/'decisions'/m/'final.json').exists() for f in factors for m in models):break
  if not worked:time.sleep(15)
 with job_lock(OUT/'finalize') as mine:
  if not mine or (OUT/'finalize/complete.json').exists():return
  archive=ROOT/(HERE.name+'_diagnostics.tar.gz');tmp=archive.with_suffix('.partial')
  with tarfile.open(tmp,'w:gz') as t:
   for base in (HERE,OUT):
    for p in base.rglob('*'):
     if p.is_file() and p.suffix in ('.json','.py','.sh','.md','.log','.txt','.csv'):t.add(p,arcname=str(p.relative_to(ROOT)))
  os.replace(tmp,archive);save_json(OUT/'finalize/complete.json',dict(archive=str(archive),sha256=sha(archive)))
if __name__=='__main__':
 if sys.argv[1]=='check':check()
 elif sys.argv[1]=='work':work()
 elif sys.argv[1]=='run':run(float(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]))
