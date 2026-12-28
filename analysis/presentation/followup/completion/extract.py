"""Extract and verify numerical data against external original archives.
No private source paths or image pixels are included in the reduced data.
"""
import argparse,csv,hashlib,json,tarfile,zipfile,math,io
from pathlib import Path
from collections import defaultdict
import numpy as np

def sha(b):return hashlib.sha256(b).hexdigest()
def run(archives,repo,here):
    prefix='vit-finite-radius/'
    naver='FR_NAVER_Development_Summaries.tar.gz'; rotary='E3_5c_Complete_20261212T221110Z.tar.gz'
    with zipfile.ZipFile(repo) as z,tarfile.open(archives/naver) as t:
        previous=z.read(prefix+'analysis/presentation/followup/additional/development_endpoints.csv').decode();dev=list(csv.DictReader(io.StringIO(previous)));assert len(dev)==36
        norms=z.read(prefix+'analysis/presentation/results/positional_vector_norms.csv');(here/'norms.csv').write_bytes(norms)
        names=t.getnames();assert len(names)==22 and len(set(names))==22
        for model in sorted({n.split('/')[0] for n in names}):
            ref=json.loads(z.read(prefix+'gpu_replay_e4/references/'+model+'/0000_raw/result.json')); pins=ref['pins'];s={}
            for k in ('summary','identity'):
                n=model+'/'+k+'.json';b=t.extractfile(n).read();assert sha(b)==pins[k],n;s[k]=json.loads(b)
            assert s['summary']['identity']==s['identity'];clean=s['summary']['setup']['clean']
            for ray in ('S1','Full'):
                for cal in ('raw','centered'):
                    dev.append(dict(panel='e211',model=model,role=ray+'_'+cal,clean_ce=clean,perturbed_ce=s['summary']['results'][ray][cal]['CE_A'],archive=naver,member=model+'/summary.json',sha256=pins['summary'],source_ray=ray+'/'+cal))
    with (here/'development_endpoints.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=dev[0]);w.writeheader();w.writerows(dev)
    arr={};sources=[];parts=defaultdict(dict);root='E3_5c_Heldout_RestartTransfer_v1/'
    with tarfile.open(archives/rotary) as t:
        planb=t.extractfile(root+'plan.json').read();plan=json.loads(planb);planh=sha(planb)
        runner=sha(t.extractfile(root+'evaluate.py').read());geom=sha(t.extractfile(root+'geometry_reference.py').read())
        for model,s in plan.items():assert geom==s['geometry_sha256']
        for slot in range(1,9):
            member=root+f'results/GPU{slot}.jsonl';b=t.extractfile(member).read();rows=[json.loads(l) for l in b.splitlines()];meta=rows[0];model=meta['key'];s=plan[model];part=meta['part'];assert meta['type']=='metadata' and meta['slot']==slot and rows[-1]=={'type':'complete'}
            assert meta['plan_sha256']==planh and meta['checkpoint_sha256']==s['checkpoint_sha256'] and meta['manifest_sha256']==s['manifest_sha256']; assert part not in parts[model]
            for k in s['vectors']:
                v=np.array(s['vectors'][k],dtype=np.float32);assert v.shape==(s['dimension'],) and abs(float(np.linalg.norm(v))-s['reference'][k]['L2'])<=2e-6
            # Recheck development and calibration replay from the actual recorded batches.
            A=meta['replay']['A'];C=meta['replay']['C'];assert sum(len(x['indices']) for x in A)==1280 and sum(len(x['indices']) for x in C)==256
            assert abs(sum(sum(x['clean_ce']) for x in A)/1280-s['clean_A'])<=2e-6
            for k in s['vectors']:
                assert abs(sum(sum(x['vectors'][k]['ce']) for x in A)/1280-s['reference'][k]['CE'])<=2e-6
                for cal in ('raw','centered'):
                    rho=math.sqrt(sum(x['vectors'][k]['geometry'][cal][0] for x in C)/sum(x['vectors'][k]['geometry'][cal][1] for x in C));assert abs(rho-s['reference'][k]['rho'][cal])<=2e-6
            batch=rows[1:-1];assert all(x['type']=='batch' and x['split']=='E' and set(x['vectors'])==set(s['vectors']) and len(x['indices'])==4 for x in batch)
            parts[model][part]=batch;sources.append(dict(member=member,sha256=sha(b),model=model,part=part,images=len(batch)*4,plan_sha256=planh,checkpoint_sha256=s['checkpoint_sha256'],manifest_sha256=s['manifest_sha256'],runner_planned_sha256=s['runner_sha256'],runner_archived_sha256=runner,geometry_sha256=geom))
        for model,s in plan.items():
            assert set(parts[model])==set(range(s['parts']));rows=[x for p in sorted(parts[model]) for x in parts[model][p]];ids=np.array([i for x in rows for i in x['indices']],dtype=np.int64);assert len(ids)==len(np.unique(ids))==8464
            arr[model+'__indices']=ids;arr[model+'__clean']=np.array([v for x in rows for v in x['clean_ce']],dtype=np.float64)
            for k in s['vectors']:arr[model+'__'+k]=np.array([v for x in rows for v in x['vectors'][k]['ce']],dtype=np.float64)
    assert np.array_equal(arr['swin_mixed_tiny__indices'],arr['deit_axial_small__indices']);assert all(np.isfinite(a).all() for a in arr.values())
    np.savez_compressed(here/'rotary_E.npz',**arr)
    with (here/'rotary_sources.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=sources[0]);w.writeheader();w.writerows(sources)
    print('PASS 22 NAVER source pins; 8 rotary workers; 16,928 images across two models; A/C replay checks; runner planned vs archived equal:',all(x['runner_planned_sha256']==x['runner_archived_sha256'] for x in sources))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archives',type=Path,required=True);p.add_argument('--prior-repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);run(a.archives,a.prior_repo,a.out)
