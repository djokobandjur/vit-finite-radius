from core import *
import argparse,csv,io,subprocess,sys
import numpy as np
from e8_analysis import MODELS,GROUPS,DENSE

def npz(p,**kw):
 b=io.BytesIO();np.savez_compressed(b,**kw);atomic_bytes(p,b.getvalue())
def rows(stage):
 return (read(HERE/'pilot_E3.json') if (HERE/'pilot_E3.json').exists() else read(HERE/'pilot_samples.json')['splits']['A'][:2]) if stage=='pilot' else read(ROOT/'E7_Blockwise_v2/E7_images.json')[:256]
def job(stage,m,g):
 import torch
 from runtime import load_model,build_space,Batches
 from measure_e8 import layout,edit,measure
 spec=read(HERE/'spec.json')['models'][m];model,tf=load_model(m,spec);op=build_space(model,g,spec['groups'][g]);names,heads,where=layout(op,g)
 vs=[edit(op,k) for k in range(2)];rel=[float(v.norm())/op.norm for v in vs]; rr=rows(stage);name=m+'_'+g
 folder=HERE/'results'/stage;folder.mkdir(parents=True,exist_ok=True);p=folder/(name+'.npz');cache=HERE/'cache'/stage/name;cache.mkdir(parents=True,exist_ok=True)
 ident=dict(code=sha(HERE/'SHA256SUMS'),rows=hashlib.sha256(json.dumps(rr,sort_keys=True).encode()).hexdigest(),model=m,group=g)
 if (cache/'identity.json').exists():assert read(cache/'identity.json')==ident
 else:save_json(cache/'identity.json',ident)
 if stage=='refine':raise ValueError('invalid stage')
 started=cache/'started.json'
 if not started.exists():save_json(started,time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
 for i,row in enumerate(rr):
  dest=cache/f'{i:04d}.npz'
  if dest.exists():continue
  x,y=next(iter(Batches([row],tf,batch=1,verify=True)));a=[measure(op,v,x,y,g,heads,control=i%32==0) for v in vs]
  kw={k:np.stack([r[k] for r in a]) for k in ('f','ce','ggn','jvp','back','unit')}
  if i==0:kw.update(unit_f=a[0]['unit_f'],unit_ggn=a[0]['unit_ggn'])
  npz(dest,**kw);print(stage,name,i,flush=True)
 data=[np.load(cache/f'{i:04d}.npz') for i in range(len(rr))];kw={k:np.stack([r[k] for r in data]) for k in ('f','ce','ggn','jvp','back','unit')}
 npz(p,**kw,model=m,group=g,started_utc=read(started),image_id=[r.get('image_id',r['path']) for r in rr],weights_sha256=spec['sha256'],relative_size=rel,blocks=names,unit_block=where,unit_f=data[0]['unit_f'],unit_ggn=data[0]['unit_ggn'],fine_case=np.empty((0,2),int),fine_f=np.empty((0,135,12)),fine_unit=np.empty((0,21)))
 op.close()
def refine(m,g):
 from runtime import load_model,build_space,Batches
 from measure_e8 import layout,edit,measure
 folder=HERE/'results/main';name=m+'_'+g;p=folder/(name+'.npz');todo=[(i,j) for mm,gg,i,j in read(folder/'refine.json')['cases'] if (mm,gg)==(m,g)]
 if not todo:return
 with np.load(p) as z:kw={k:z[k] for k in z.files}
 existing={tuple(x) for x in kw['fine_case']};todo=[x for x in todo if x not in existing]
 if not todo:return
 spec=read(HERE/'spec.json')['models'][m];model,tf=load_model(m,spec);op=build_space(model,g,spec['groups'][g]);_,heads,_=layout(op,g);vs=[edit(op,k) for k in range(2)];rr=rows('main')
 for i,j in todo:
  x,y=next(iter(Batches([rr[i]],tf,batch=1,verify=True)));a=measure(op,vs[j],x,y,g,heads,dense=True,restore=False)
  kw['fine_case']=np.concatenate([kw['fine_case'],[[i,j]]]);kw['fine_f']=np.concatenate([kw['fine_f'],a['f'][None]]);kw['fine_unit']=np.concatenate([kw['fine_unit'],a['unit'][None]]);npz(p,**kw);print('refine',name,i,j,flush=True)
 op.close()
def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['pilot','main','refine']);a.add_argument('--job',nargs=2);a=a.parse_args()
 if a.job:
  if a.stage=='refine':refine(*a.job)
  else:job(a.stage,*a.job)
  return
 if a.stage=='main':
  assert len(rows('main'))==256 and len({r['path'] for r in rows('main')})==256
  assert all((HERE/'results/pilot'/(m+'_'+g+'.npz')).exists() for m in MODELS for g in GROUPS)
 failed=[]
 for m in MODELS:
  for g in GROUPS:
   name=m+'_'+g
   with job_lock(HERE/'locks'/a.stage/name) as mine:
    if not mine:continue
    if a.stage!='refine' and (HERE/'results'/a.stage/(name+'.npz')).exists():continue
    r=subprocess.run([sys.executable,'-B','-u',__file__,a.stage,'--job',m,g]);
    if r.returncode:failed.append(name)
 print('FAILED',failed);sys.exit(bool(failed))
if __name__=='__main__':main()
