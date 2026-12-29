from pathlib import Path
from core import *
from prepare import DATA
from measure import measure
from benchmark import benchmark
import argparse,torch
from PIL import Image
from runtime import load_model,build_space
OUT=HERE/'results'; S=read(HERE/'spec.json'); R=read(HERE/'source/rays.json')
def job(m,g,stage,d):
 r=R[m+'_'+g]; assert r['factor']==1 and r['checkpoint']==S['models'][m]['sha256']
 src=read(HERE/'source/resolved_rays.json')[m+'_'+g]
 vec={}
 for k in ('S1','Full'):
  p=Path(src[k]);assert sha(p)==r['sha256'][k],p
  vec[k]=torch.load(p,map_location='cpu',weights_only=True).cuda();assert vec[k].dtype==torch.float64 and torch.isfinite(vec[k]).all()
 model,tf=load_model(m,S['models'][m]);op=build_space(model,g,S['models'][m]['groups'][g]);assert all(v.shape==(op.d,) for v in vec.values())
 rows=read(HERE/'source/A_C_samples.json')['splits']['A'][:2] if stage!='main' else read(HERE/'E7_images.json')
 ident=dict(code=sha(HERE/'SHA256SUMS'),images=sha(HERE/('source/A_C_samples.json' if stage!='main' else 'E7_images.json')),model=m,group=g,stage=stage)
 for i,row in enumerate(rows):
  p=d/f'{i:04d}.json'
  if p.exists():assert read(p)['identity']==ident;continue
  path=DATA/row['path'];assert 'sha256' not in row or sha(path)==row['sha256']
  with Image.open(path) as im:x=tf(im.convert('RGB')).unsqueeze(0).cuda().double()
  y=torch.tensor([int(row['label'])],device='cuda'); start=time.time();torch.cuda.reset_peak_memory_stats();res={}
  for cal in ('layer','output'):
   for k in ('S1','Full'):
    res[cal+'_'+k]=(benchmark if stage=='benchmark' else measure)(op,vec[k]*r['calibration'][k+'_'+cal]['alpha'],x,y)
  save_json(p,dict(identity=ident,path=row['path'],first_measurement_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(start)),seconds=time.time()-start,peak_bytes=torch.cuda.max_memory_allocated(),rays=res));
  if i%32==0 or stage!='main':print(stage,m,g,i,flush=True)
 save_json(d/'done.json',dict(identity=ident,count=len(rows)));op.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['pilot','main','benchmark']);ap.add_argument('--job',required=True);a=ap.parse_args();
 if a.stage=='main':assert all((OUT/'pilot'/f'{m}_{g}'/'done.json').exists() for m in S['main_models'] for g in ('qkv','mlp'))
 if a.stage=='main':assert all((OUT/'benchmark'/f'{m}_{g}'/'done.json').exists() for m in S['main_models'] for g in ('qkv','mlp'))
 for m in S['main_models']:
  for g in ('qkv','mlp'):
   if f'{m}_{g}'!=a.job:continue
   d=OUT/a.stage/f'{m}_{g}'
   with job_lock(d) as mine:
    if not mine or (d/'done.json').exists():continue
    try:job(m,g,a.stage,d)
    except Exception as e:save_json(d/'error.json',dict(error=repr(e)));raise
if __name__=='__main__':main()
