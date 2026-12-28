"""Per-contrast runner. Supply two deterministic P4 ray functions and a batch of one."""
import hashlib,json,os
from pathlib import Path
from policy import T,predict,screen

def digest(raw):return hashlib.sha256(raw).hexdigest()
def save(folder,name,obj):
    raw=json.dumps(obj,sort_keys=True,allow_nan=False).encode()
    with (folder/name).open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return digest(raw)

def run_case(folder,meta,fs,y,candidate,expected_hash,engine=None):
    if not __debug__:raise RuntimeError('run without -O')
    if engine is None:
        import numerics as engine
        if not y.is_cuda or y.shape!=(1,):raise ValueError('one CUDA label required')
    raw=Path(candidate).read_bytes()
    if digest(raw)!=expected_hash:raise ValueError('candidate changed')
    params=json.loads(raw)
    if len(fs)!=2 or meta['metric'] not in ('raw','centered'):raise ValueError('case')
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    key={k:meta[k] for k in ('model','image_id','metric','manifest_sha256')}
    cache=[{},{}]
    row={}
    for i,t in enumerate(T):
        s,a=[engine.measure(f,y,t,y.device) for f in fs]
        cache[0][t]=s
        cache[1][t]=a
        if i==0:
            if abs(a['CE']-s['CE'])>1e-9:raise ValueError('clean mismatch')
            row['clean_ce']=s['CE']
        for label,col in zip('LGH',('grad','G','H')):
            row[label+str(i)]=a[col]-s[col]
    p0=row['L0']+.5*row['G0']
    first=save(folder,'01_early.json',dict(key=key,candidate=expected_hash,features=row,
               P0=p0,scores=predict(row,params)))
    b=engine.benchmark(fs,y,'Adaptive-B',None)
    q=screen(b['P'],b['D'],params['qb']) if b['accepted'] else None
    second=save(folder,'02_B.json',dict(previous=first,B=b,screen=q))
    refs=[engine.integrate(c,lambda t:engine.measure(f,y,t,y.device)) for c,f in zip(cache,fs)]
    s,a=refs
    p=(a['L']+a['IG'])-(s['L']+s['IG'])
    d=a['D']-s['D']
    ok=all(r['status']=='PASS' for r in refs)
    Y=bool(p*d<0) if ok and p and d else None
    Y0=bool(p0*d<0) if ok and p0 and d else None
    error=(bool(b['pred'])!=Y) if b['accepted'] and Y is not None else None
    return save(folder,'03_reference.json',dict(previous=second,refs=refs,P=p,D=d,
          Y=Y,Y0=Y0,B_error=error,endpoint_gap=abs(b['D']-d)))

