"""Fixed-ray E5-A scoring; no endpoint-dependent selection or fitting."""
import json, hashlib, math, os
from pathlib import Path
H=Path(__file__).resolve().parent
SPEC=json.loads((H/'spec.json').read_text())
ROWS=json.loads((H/'E5_candidate_v1.json').read_text())
ROOT=H.parent/(H.name+'_results')
PREFLIGHT=H.parent/'DECOUPLING_E5A_Preflight_v0.6'
MODES=('raw','centered'); NODES=(0.,.25,.5,.75)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.tmp.{os.getpid()}')
    with q.open('w') as f:json.dump(obj,f,allow_nan=False,separators=(',',':'));f.write('\n')
    os.replace(q,p)

def path_for(model,i):return ROOT/'cases'/model/f'{i:04d}.json'

def audit_index(i):return i in SPEC['pilot_indices'] or i%SPEC['audit_stride']==0

def predictions(rays):
    l=[b['L']-a['L'] for a,b in zip(rays[0]['nodes'],rays[1]['nodes'])]
    g0=rays[1]['nodes'][0]['G']-rays[0]['nodes'][0]['G']
    m1=l[2];m2=(l[1]+l[3])/2; c=(2/3)*(l[1]-2*l[2]+l[3])
    return dict(l=l,P0=l[0]+.5*g0,mid=m1,m2=m2,correction=c,three=m1+c,accepted=abs(c)<abs(m1))

def score(rays,p):
    d=(rays[1]['endpoint']-rays[1]['nodes'][0]['CE'])-(rays[0]['endpoint']-rays[0]['nodes'][0]['CE'])
    def err(x):return None if d==0 else (x==0 or (x>0)!=(d>0))
    return dict(**p,D=d,truth_tie=d==0,local_error=err(p['P0']),mid_error=err(p['mid']),m2_error=err(p['m2']),three_error=err(p['three']))

def verify_inputs():
    assert sha(H/'E5_candidate_v1.json')==SPEC['candidate_sha256']
    assert len(ROWS)==len({r['image_id'] for r in ROWS})==len({r['sha256'] for r in ROWS})==1024
    assert len(SPEC['models'])==len(set(SPEC['models']))==18
    for n,h in SPEC['preflight_files'].items():assert sha(PREFLIGHT/n)==h,('preflight source mismatch',n)

def read_case(model,i):
    p=path_for(model,i);r=json.loads(p.read_text())
    assert r['model']==model and r['index']==i and r['image']==ROWS[i] and r['dataset_sha256']==SPEC['candidate_sha256'] and r['version']==SPEC['version'],p
    assert r['status'] in ('PASS','REVIEW') and set(r['modes'])==set(MODES),p
    return r
