#!/usr/bin/env python3
"""Replay E5 on a relocated workspace with explicit local model/data/runtime bindings.
Historical source files are verified and imported unchanged; only path globals and
in-memory path fields are rebound. Never regenerate, resume or alter old results.
"""
import argparse, copy, hashlib, importlib.util, json, math, os, sys
from pathlib import Path
from stage import read, sha, rel, R

def require(ok,message):
    if not ok:raise ValueError(message)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('workspace','checkpoint','vendor','timm-root','imagenet','report'):a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--model',default='deit_P1');a.add_argument('--index',type=int,choices=[0,64,511,1023],default=0);a.add_argument('--check-only',action='store_true');args=a.parse_args()
    w=args.workspace.resolve();p=w/'DECOUPLING_E5A_Preflight_v0.6';prod=w/'DECOUPLING_E5A_Production_v1.0'
    require((w/'.fr_workspace').is_file(),'Use a workspace created by portable/stage.py')
    require(not args.report.exists(),'Report already exists')
    require(not args.report.resolve().is_relative_to(R),'Report must be outside the repository')
    source_registry=read(R/'experiments/source_registry.json')
    for name in ('core.py','spec.json','E5_candidate_v1.json'):
        rec=next(r for r in source_registry if r['file']=='experiments/DECOUPLING_E5A_Production_v1.0/'+name)
        require(sha(prod/name)==rec['included_sha256'],'Production source mismatch: '+name)
    spec=read(prod/'spec.json');require(args.model in spec['models'],'Unknown primary E5 model')
    for n,h in spec['preflight_files'].items():require(sha(p/n)==h,'Preflight source mismatch: '+n)
    require(sha(prod/'E5_candidate_v1.json')==spec['candidate_sha256'],'Candidate manifest mismatch')
    original=read(p/'runtime_manifest.json');s=copy.deepcopy(next(s for s in original['models'] if s['name']==args.model));require(not s['pending'],'Unresolved model source')
    # Original pin and exact relative vendor layout are retained; local absolute paths are not stored in the repository.
    s['checkpoint']=str(args.checkpoint.resolve());v=args.vendor.resolve()
    s['backend']=str(v/('SwinTransformer/models' if s['family']=='swin' else 'deit')/Path(s['backend']).name)
    if s['config']:s['config']=str(w/'pinned_model_sources'/s['config_sha256'])
    for key in ('checkpoint','backend','config'):
        if s.get(key):require(sha(Path(s[key]))==s[key+'_sha256'],'File pin mismatch: '+key)
    if s['family']=='deit':
        for n,h in [('models_v2.py','31847b6e7e38f412391dfb61ba99444cc676364a9a0efe9a10f14c93b7bac810'),('models_v2_rope.py','b5549bd7ff61bf979f4ac0b1438e9835175a2fffe5a5cc7b21a5aea51e141cff')]:require(sha(v/'deit'/n)==h,'Vendor pin mismatch: '+n)
    import numpy as np
    for n,r in s['rays'].items():
        f=p/rel(r['path']);require(sha(f)==r['sha256'],'Ray file mismatch: '+n);x=np.load(f,allow_pickle=False)
        require(x.shape==(s['dimension'],) and x.dtype==np.float32 and np.isfinite(x).all() and hashlib.sha256(x.tobytes()).hexdigest()==r['float32_sha256'],'Ray content mismatch: '+n)
    row=read(prod/'E5_candidate_v1.json')[args.index];im=args.imagenet.resolve()/rel(row['path']);require(sha(im)==row['sha256'],'Image content mismatch')
    stored=read(R/'gpu_replay/reports'/f'E5__{args.model}__position.json');refs={}
    for c in stored['cases']:
        if c['index']!=args.index:continue
        f=R/'gpu_replay/references'/(c['reference_sha256']+'.json');require(sha(f)==c['reference_sha256'],'Reference mismatch');old=read(f);require(old['model']==args.model and old['index']==args.index and old['image']==row,'Reference identity mismatch');refs[c['mode']]=old['modes'][c['mode']]
    require(set(refs)=={'raw','centered'},'Missing archived reference')
    report=dict(model=args.model,index=args.index,ray_files=len(s['rays']),image_sha256=row['sha256'],checkpoint_sha256=s['checkpoint_sha256'],gpu_execution=False)
    if args.check_only:report['status']='INPUTS_VERIFIED_NOT_GPU_READY'
    else:
        require(args.timm_root.is_dir(),'Missing timm runtime directory')
        sys.path[:0]=[str(args.timm_root.resolve()),str(p),str(prod)]
        import preflight as P
        require(Path(P.__file__).resolve()==p/'preflight.py','Wrong preflight module')
        P.VENDOR=v;P.DATA=args.imagenet.resolve();P.AUDIT=w/'unused_legacy_audit';P.SPECS[args.model]=s
        # These verified original functions implement the historical numerical operator.
        ident=P.identity(s);require(ident['status']=='PASS','Original identity check failed')
        torch=P.runtime();torch.set_num_threads(1);torch.set_num_interop_threads(1)
        import timm,torch.nn.functional as F
        from PIL import Image
        from torchvision import transforms as T
        import measure as M, core as C
        require(Path(M.__file__).resolve()==p/'measure.py' and Path(C.__file__).resolve()==prod/'core.py','Unexpected numerical module')
        require(timm.__version__=='0.3.2' and Path(timm.__file__).resolve().is_relative_to(args.timm_root.resolve()),'Unexpected timm runtime')
        tf=T.Compose([T.Resize(256,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
        mapping=read(p/'samples.json')['class_to_idx'];y=torch.tensor([mapping[row['wnid']]],device='cuda')
        with Image.open(im) as image:x=tf(image.convert('RGB')).unsqueeze(0).cuda().double()
        op=P.Operator(s,torch);op.instrument();op.fp64();report.update(gpu_execution=True,torch=str(torch.__version__),timm=str(timm.__version__),gpu=torch.cuda.get_device_name(0),numeric_values=0,exact_values=0,max_abs_error=0.,max_error_over_tolerance=0.,mismatches=[],cases=[])
        def compare(a,b,tag):
            a,b=float(a),float(b);require(math.isfinite(a) and math.isfinite(b),'Nonfinite comparison');d=abs(a-b);ratio=d/(1e-9+1e-6*abs(b));report['numeric_values']+=1;report['exact_values']+=int(a==b);report['max_abs_error']=max(report['max_abs_error'],d);report['max_error_over_tolerance']=max(report['max_error_over_tolerance'],ratio)
            if ratio>1:report['mismatches'].append([tag,a,b,ratio])
        for mode in ('raw','centered'):
            ref=refs[mode];rays=[];ok=True
            for j,k in enumerate(('S1','Full')):
                v=torch.from_numpy(np.load(p/s['rays'][k+'_'+mode]['path'],allow_pickle=False)).cuda().double();f=lambda t:op.f(t*v,x);nodes=[]
                for q,t in enumerate(C.NODES):
                    a=torch.tensor(t,device='cuda',dtype=torch.float64)
                    with torch.no_grad():
                        z,dz=torch.func.jvp(f,(a,),(torch.ones_like(a),));prob=z.softmax(-1);mu=(prob*dz).sum(-1,keepdim=True);n=dict(t=t,CE=float(F.cross_entropy(z,y)),L=float((mu-dz).gather(-1,y[:,None]).sum()),G=float((prob*(dz-mu).square()).sum()))
                    if ref['audit_performed']:
                        q0=M.node(f,y,t,y.device);ok=ok and q0['pass_numerical'] and all(abs(n[key]-q0[key])<=1e-10+1e-8*abs(q0[key]) for key in ('CE','L','G'))
                    for key in ('CE','L','G'):compare(n[key],ref['rays'][j]['nodes'][q][key],f'{mode}/{k}/{t}/{key}')
                    nodes.append(n)
                with torch.no_grad():end=float(F.cross_entropy(op.f(v,x),y))
                compare(end,ref['rays'][j]['endpoint'],f'{mode}/{k}/CE1');rays.append(dict(nodes=nodes,endpoint=end))
            score=C.score(rays,C.predictions(rays))
            for k in ('D','P0','mid','m2','three','correction'):compare(score[k],ref[k],mode+'/'+k)
            for k in ('accepted','truth_tie','local_error','mid_error','m2_error','three_error'):
                if score[k]!=ref[k]:report['mismatches'].append([mode,k,score[k],ref[k]])
            if ref['audit_performed'] and ok!=ref['numerical_ok']:report['mismatches'].append([mode,'audit',ok,ref['numerical_ok']])
            report['cases'].append(dict(mode=mode,rays=rays,score=score,audit=ok if ref['audit_performed'] else None))
        require(report['numeric_values']==64,'Unexpected comparison count');report['status']='PASS' if not report['mismatches'] else 'REVIEW'
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2));return 1 if report['status']=='REVIEW' else 0
if __name__=='__main__':
    if sys.flags.optimize:raise SystemExit('Do not run Python -O')
    sys.exit(main())
