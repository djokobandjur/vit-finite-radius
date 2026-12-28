"""One model per process; identical preflight operator and preprocessing."""
import argparse,sys,time,os
from core import *

def main():
    a=argparse.ArgumentParser();a.add_argument('--model',choices=SPEC['models'],required=True);a.add_argument('--stage',choices=['pilot','production'],required=True);args=a.parse_args();model=args.model
    verify_inputs();sys.path.insert(0,str(PREFLIGHT));import preflight as P;import measure as M
    import numpy as np
    s=P.SPECS[model];ident=P.identity(s);assert ident['status']=='PASS',ident
    torch=P.runtime();import torch.nn.functional as F;from PIL import Image;from torchvision import transforms;import timm
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    samples=json.loads((P.H/'samples.json').read_text());mapping=samples['class_to_idx'];ref=json.loads((H/'historical_replay.json').read_text())[model]
    tf=transforms.Compose([transforms.Resize(256,interpolation=transforms.InterpolationMode.BICUBIC),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    def load(row,check_hash=False):
        p=Path(row['path']);assert not p.is_absolute() and '..' not in p.parts and p.parent.name in mapping
        if check_hash:assert p.stem==row['image_id'] and p.parent.name==row['wnid'] and sha(P.DATA/p)==row['sha256'],('image mismatch',str(p))
        y=mapping[p.parent.name];assert row.get('label',y)==y
        with Image.open(P.DATA/p) as im:x=tf(im.convert('RGB')).unsqueeze(0)
        return x.cuda().double(),torch.tensor([y],device='cuda')
    op=P.Operator(s,torch);op.instrument();op.fp64();rays={k:torch.from_numpy(np.load(P.H/s['rays'][k]['path'],allow_pickle=False)).cuda().double() for k in ('S1_raw','Full_raw','S1_centered','Full_centered')}
    def fast_node(f,y,t):
        a=torch.tensor(t,device='cuda',dtype=torch.float64)
        with torch.no_grad():
            z,j=torch.func.jvp(f,(a,),(torch.ones_like(a),));assert z.shape==j.shape==(1,1000) and z.dtype==j.dtype==torch.float64
            prob=z.softmax(-1);mean=(prob*j).sum(-1,keepdim=True)
            return dict(t=t,CE=M.scalar(F.cross_entropy(z,y)),L=M.scalar(mean.squeeze()-j[0,y.item()]),G=M.scalar((prob*(j-mean).square()).sum()))
    def calc(x,y,mode,checked):
        rr=[];ok=True
        for k in ('S1','Full'):
            v=rays[k+'_'+mode];f=lambda t:op.f(t*v,x)
            nodes=[]
            for t in NODES:
                n=fast_node(f,y,t)
                if checked:
                    q=M.node(f,y,t,y.device)
                    equal=all(abs(n[k]-q[k])<=1e-10+1e-8*abs(q[k]) for k in ('CE','L','G'))
                    n['audit']=dict(reference=q,fast_match=equal);ok=ok and equal and q['pass_numerical']
                nodes.append(n)
            rr.append(dict(nodes=nodes))
        pred=predictions(rr) # evaluate all predictors and acceptance BEFORE endpoints
        for ray,k in zip(rr,('S1','Full')):
            with torch.no_grad():ray['endpoint']=M.scalar(F.cross_entropy(op.f(rays[k+'_'+mode],x),y))
        return dict(rays=rr,**score(rr,pred),audit_performed=checked,numerical_ok=ok if checked else None)
    # Repeat the same historical images on every fresh process, compare to the complete A/C replay.
    hist=[]; maxdiff=0.
    for old in ref['numerical']:
        x,y=load(old['image']);r=calc(x,y,old['mode'],True);assert r['numerical_ok'];o=old['result']
        for a,b in zip(r['rays'],o['rays']):
            for v,w in zip(a['nodes'],b['nodes']):
                for k in ('CE','L','G'):
                    diff=abs(v[k]-w[k]);maxdiff=max(maxdiff,diff);assert diff<=1e-9+1e-6*abs(w[k]),('historical replay',k,v[k],w[k])
            diff=abs(a['endpoint']-b['endpoint']);maxdiff=max(maxdiff,diff);assert diff<=1e-9+1e-6*abs(b['endpoint'])
        hist.append(dict(image=old['image'],mode=old['mode'],result=r))
    receipt=dict(model=model,stage=args.stage,identity=ident,torch=str(torch.__version__),timm=str(timm.__version__),timm_path=timm.__file__,gpu=torch.cuda.get_device_name(),gpu_uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','unknown')),uid=os.getuid(),host=os.uname().nodename,historical_maxdiff=maxdiff,historical=hist,historical_convergence=s['historical_convergence'],provisional_config=s['provisional_config'],dataset_sha256=SPEC['candidate_sha256'])
    save(ROOT/'receipts'/model/f'{args.stage}.json',receipt)
    print(model,'historical replay PASS',maxdiff,flush=True)
    indices=SPEC['pilot_indices'] if args.stage=='pilot' else range(len(ROWS))
    for i in indices:
        if path_for(model,i).exists():read_case(model,i);continue
        tick=time.monotonic();row=ROWS[i];x,y=load(row,True);checked=audit_index(i);modes={m:calc(x,y,m,checked) for m in MODES};ok=all(r['numerical_ok'] is not False for r in modes.values())
        save(path_for(model,i),dict(model=model,index=i,image=row,label=int(y.item()),version=SPEC['version'],dataset_sha256=SPEC['candidate_sha256'],status='PASS' if ok else 'REVIEW',modes=modes,seconds=time.monotonic()-tick))
        if not ok:raise RuntimeError(f'Numerical REVIEW preserved: {model}/{i}; investigate before continuing')
        if args.stage=='pilot' or i%16==0 or i==1023:print(model,i,'PASS',f'{time.monotonic()-tick:.3f}s',flush=True)
    print(model,args.stage,'finished',f'{time.monotonic()-start:.2f}s', 'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
if __name__=='__main__':main()
