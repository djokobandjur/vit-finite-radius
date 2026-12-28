import os, sys, json, hashlib, math, time, traceback, subprocess, fcntl
from pathlib import Path
ROOT = Path.cwd().resolve()
OUT = ROOT/'FR_GPU_Replay_v1'
E5 = ROOT/'DECOUPLING_E5A_Production_v1.0'
E6 = ROOT/'DECOUPLING_E5B_Full_Production_v1.0'
AMP = ROOT/'DECOUPLING_E5B1_Fixed_Rays_v1.0'
ATOL, RTOL = 1e-9, 1e-6

def read(p): return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def pin(p,h):
    assert sha(p)==h, ('SHA mismatch',str(p))
def save(p,r):
    q=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    q.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n'); q.chmod(0o664); q.replace(p)
def compare(a,b,tag,r):
    a,b=float(a),float(b)
    d=abs(a-b); tol=ATOL+RTOL*abs(b)
    assert math.isfinite(a) and math.isfinite(b)
    r['n_values']+=1; r['max_abs_error']=max(r['max_abs_error'],d)
    r['max_error_over_tolerance']=max(r['max_error_over_tolerance'],d/tol)
    if d>tol:r['mismatches'].append([tag,a,b,d,tol])
def audit(a,b,tag,r):
    if b not in (None,''):
        r['n_audit']+=1
        if b in (False,'FAIL'):r['historical_audit_failures']+=1
        if a!=b:r['mismatches'].append([tag,a,b])
def e5(model,r):
    pin(E5/'core.py','ac9cc933a2480618c10ba90819d70cd580b8599db78bf91f76287f903888d3ea')
    pin(E5/'spec.json','54afb10683d781420faf4e9264497a0b27157f865af9024770d95891dd4f39a0')
    sys.path.insert(0,str(E5)); import core as C
    C.verify_inputs(); sys.path.insert(0,str(C.PREFLIGHT))
    import preflight as P, measure as M, numpy as np
    s=P.SPECS[model]; assert P.identity(s)['status']=='PASS'
    torch=P.runtime(); import torch.nn.functional as F
    from torchvision import transforms as T
    from PIL import Image
    tf=T.Compose([T.Resize(256,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    op=P.Operator(s,torch); op.instrument(); op.fp64()
    vec={k:torch.from_numpy(np.load(P.H/s['rays'][k]['path'],allow_pickle=False)).cuda().double() for k in ('S1_raw','Full_raw','S1_centered','Full_centered')}
    mapping=read(P.H/'samples.json')['class_to_idx']
    for i in (0,64,511,1023):
        p=C.path_for(model,i); old=C.read_case(model,i); row=C.ROWS[i]
        pin(P.DATA/row['path'],row['sha256']); y=torch.tensor([mapping[row['wnid']]],device='cuda'); assert y.item()==old['label']
        with Image.open(P.DATA/row['path']) as im:x=tf(im.convert('RGB')).unsqueeze(0).cuda().double()
        for mode in C.MODES:
            ref=old['modes'][mode]; rays=[]; ok=True
            for j,k in enumerate(('S1','Full')):
                v=vec[k+'_'+mode]; f=lambda t:op.f(t*v,x); nodes=[]
                for q,t in enumerate(C.NODES):
                    a=torch.tensor(t,device='cuda',dtype=torch.float64)
                    with torch.no_grad():
                        z,dz=torch.func.jvp(f,(a,),(torch.ones_like(a),)); prob=z.softmax(-1); mu=(prob*dz).sum(-1,keepdim=True)
                        n=dict(t=t,CE=float(F.cross_entropy(z,y)),L=float((mu-dz).gather(-1,y[:,None]).sum()),G=float((prob*(dz-mu).square()).sum()))
                    if ref['audit_performed']:
                        a0=M.node(f,y,t,y.device); ok=ok and a0['pass_numerical'] and all(abs(n[k0]-a0[k0])<=1e-10+1e-8*abs(a0[k0]) for k0 in ('CE','L','G'))
                    for k0 in ('CE','L','G'):compare(n[k0],ref['rays'][j]['nodes'][q][k0],f'{i}/{mode}/{k}/{t}/{k0}',r)
                    nodes.append(n)
                with torch.no_grad():end=float(F.cross_entropy(op.f(v,x),y))
                compare(end,ref['rays'][j]['endpoint'],f'{i}/{mode}/{k}/CE1',r); rays.append(dict(nodes=nodes,endpoint=end))
            audit(ok,ref['numerical_ok'],f'{i}/{mode}/audit',r)
            score=C.score(rays,C.predictions(rays))
            for k in ('D','P0','mid','m2','three','correction'):compare(score[k],ref[k],f'{i}/{mode}/{k}',r)
            for k in ('accepted','truth_tie','local_error','mid_error','m2_error','three_error'):
                if score[k]!=ref[k]:r['mismatches'].append([f'{i}/{mode}/{k}',score[k],ref[k]])
            r['cases'].append(dict(index=i,mode=mode,reference_sha256=sha(p),rays=rays,score=score,audit=ok if ref['audit_performed'] else None))

def e6(model,group,r):
    pin(E6/'spec.json','35b57c60dc9daafe35aadc9ceb8b9d8894947e1909a2b2d49bd1a3b86217c38a')
    sys.path.insert(0,str(E6)); import core as C
    names=('runtime.py','tasks.py','evaluation.py','model_sources.py','run.py','core.py')
    pin(E6/'core.py','e668345739150d4d089dcfad61724f8be0a409ca6e9961879f7d545b81fed5d8')
    assert C.files_digest([E6/n for n in names])=='a9274a34b87feb60b4c4a0d59036a126148a4877c522713330fbbbb6199f2afc'
    assert C.files_digest([AMP/n for n in ('amp.py',*names)])=='80f711fd31de3a27575e521e4b2b86e23376bac5ec183e266636f37ac8a3c138'
    from runtime import load_model,build_space,Batches
    from evaluation import evaluate_pair
    from run import rows_for_stage,model_preflight
    import torch
    spec=read(E6/'spec.json'); pin(E6/'source/A_C_samples.json',spec['A_C_samples_sha256']); pin(E6/'source/E6_candidate_v1.json',spec['E6_manifest_sha256'])
    man=read(E6/'source/A_C_samples.json'); rows=rows_for_stage('main',None,man)
    base=ROOT/(E6.name+'_results'); d0=base/'main'/f'{model}_{group}_factor0.25'; ray0=read(d0/'rays.json'); ident=ray0['spec_identity']
    assert ident['weights']==spec['models'][model]['sha256'] and ident['factor']==.25 and ident['images']==spec['E6_manifest_sha256'] and ident['model']==model and ident['group']==group
    m,tf=load_model(model,spec['models'][model]); A=Batches(man['splits']['A'][:1],tf,batch=1)
    x,y=next(iter(A))
    with torch.no_grad():z=m(x).clone()
    op=build_space(m,group,spec['models'][model]['groups'][group])
    with torch.no_grad():assert torch.allclose(z,m(x),atol=1e-12,rtol=1e-12)
    model_preflight(op,m,tf,A,spec['models'][model]['groups'][group]); del A,x,y,z
    st=dict(name=model,group=group)
    for k in ('S1','Full'):
        p=d0/(k+'.pt');pin(p,ray0['sha256'][k]);v=torch.load(p,map_location='cpu',weights_only=True)
        assert v.dtype==torch.float64 and v.shape==(op.d,) and torch.isfinite(v).all() and abs(float(v.norm())-ray0['R'])<=1e-8*max(1,ray0['R']);st[k]=v
    for factor in (.25,.5,1.):
        b=base if factor==.25 else ROOT/(AMP.name+'_results')/str(factor)
        d=d0 if factor==.25 else b/'main'/(f'{model}_{group}'+('_factor0.5' if factor==.5 else ''))
        ray=read(d/'rays.json'); decision=read(b/'decisions'/model/'final.json'); assert decision['status']=='PASS' and ray['sha256']==ray0['sha256']
        rid=ident if factor==.25 else ray['identity']; assert factor==.25 or (rid['parent']==ident and rid['factor']==factor)
        st['calibration']=ray['calibration']; folder=d/('cases' if decision['attempt']==1 else 'cases_retry')
        indices=[0,50,511,1023]+([400,500] if (model,group,factor)==('beitv2_base','mlp',1.) else [])
        for i in indices:
            for cal in ('layer','output'):
                p=folder/f'{i:04d}_{cal}.json'; old=read(p); assert old['identity']==rid and old['path']==rows[i]['path']
                new=evaluate_pair(op,tf,rows[i],st,cal,audit=i%50==0)
                for a,b0 in zip(new,old['rows']):
                    assert all(a[k]==b0[k] for k in ('model','group','calibration','image_id','ray'))
                    for k in a:
                        if k.startswith(('CE','L','G')):compare(a[k],b0[k],f'{factor}/{i}/{cal}/{a["ray"]}/{k}',r)
                    audit(a['audit'],b0['audit'],f'{factor}/{i}/{cal}/{a["ray"]}/audit',r)
                r['cases'].append(dict(factor=factor,index=i,calibration=cal,reference_sha256=sha(p),rows=new))
    op.close()

def worker(panel,model,group):
    r=dict(panel=panel,model=model,group=group,n_values=0,n_audit=0,historical_audit_failures=0,max_abs_error=0.,max_error_over_tolerance=0.,mismatches=[],cases=[])
    start=time.monotonic(); dest=OUT/f'{panel}__{model}__{group}.json'
    try:
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        r.update(torch=str(torch.__version__),cuda=str(torch.version.cuda),gpu=torch.cuda.get_device_name(0)); assert 'H200' in r['gpu']
        if panel=='E5':e5(model,r)
        else:e6(model,group,r)
        r['status']='PASS' if not r['mismatches'] else 'REVIEW'
    except Exception:
        r['status']='BLOCKED';r['error']=traceback.format_exc()
    r['seconds']=time.monotonic()-start;save(dest,r)
    print(r['status'],panel,model,group,'values',r['n_values'],'audit',r['n_audit'],'max ratio',r['max_error_over_tolerance'],flush=True)
    if 'error' in r:print(r['error'],flush=True)

def schedule():
    jobs=[('E5',m,'position') for m in read(E5/'spec.json')['models']]+[('E6',m,g) for m in read(E6/'spec.json')['main_models'] for g in ('qkv','mlp')]
    assert len(jobs)==42 and len(set(jobs))==42
    for job in jobs:
        name='__'.join(job);dest=OUT/(name+'.json')
        with (OUT/(name+'.lock')).open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if dest.exists():continue
            print('START',name,flush=True)
            rc=subprocess.call([sys.executable,'-B','-u',__file__,'worker',*job])
            if rc and not dest.exists():save(dest,dict(status='BLOCKED',job=job,exit=rc))
    print('LOCAL QUEUE FINISHED',len(list(OUT.glob('*.json'))),'/42 reports',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:worker(*sys.argv[2:])
    else:schedule()
