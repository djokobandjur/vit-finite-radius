"""Recover original Adaptive-B decisions and compare to the stored-node reconstruction."""
import argparse, csv, hashlib, json, subprocess, tarfile
from pathlib import Path
import pandas as pd
import numpy as np

def recover(root, archive, out):
    out.mkdir(parents=True,exist_ok=True)
    a=root/'analysis'
    d=pd.read_csv(a/'e2_e3_e6/data/positional/E3_11.csv',float_precision='round_trip')
    n=pd.read_csv(a/'presentation/data/E3_11_nodes.csv.gz',float_precision='round_trip')
    g=d.merge(n,on=['model','image_index','calibration'],validate='one_to_one').set_index('source_member',verify_integrity=True)
    proc=None
    if archive.is_file(): t=tarfile.open(archive,'r|gz')
    else:
        parts=sorted(archive.parent.glob(archive.name+'.part*')); assert len(parts)==2
        proc=subprocess.Popen(['cat',*map(str,parts)],stdout=subprocess.PIPE); t=tarfile.open(fileobj=proc.stdout,mode='r|gz')
    records=[]; seen=set()
    with t:
        for m in t:
            if m.name not in g.index or not m.isfile():continue
            assert m.name not in seen;seen.add(m.name)
            b=t.extractfile(m).read(); r=g.loc[m.name]; h=hashlib.sha256(b).hexdigest();assert h==r.source_sha256
            z=json.loads(b);assert (z['status']=='PASS')==bool(r.resolved);assert z['P']==r.P and z['D']==r.d
            q=next(x for x in z['results'] if x['method']=='Adaptive-B')
            assert q['D']==z['D'] or abs(q['D']-z['D'])<1e-12
            accepted=q['accepted']; pred=q['pred'];assert (pred is None)==(not accepted)
            wrong=bool(accepted and pred!=z['truth']) if r.resolved else None
            if r.resolved:assert z['truth']==(z['P']*z['D']<0)
            nused=None; v=None
            if r.resolved:
                for k in (4,8,16,32,64):
                    u=r[f'Q{k}']; prev=r[f'Q{k//2}']
                    if np.isfinite(u) and np.isfinite(prev) and abs(u-prev)<.5*abs(u):nused=k;v=u;break
            recon_wrong=bool(v*r.P<=0) if nused is not None else None
            records.append(dict(model=r.model,image_index=int(r.image_index),calibration=r.calibration,source_member=m.name,source_sha256=h,resolved=bool(r.resolved),reference_P=z['P'],reference_D=z['D'],original_P=q['P'],original_D=q['D'],original_accepted=accepted,original_pred=pred,original_wrong=wrong,original_grid=q['n'][0],reconstructed_grid=nused,reconstructed_P=v,reconstructed_wrong=recon_wrong))
    if proc:assert proc.wait()==0
    assert seen==set(g.index)
    df=pd.DataFrame(records).sort_values(['model','image_index','calibration']); df.to_csv(out/'e3_adaptive_original.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    v=df[df.resolved].copy(); ra=v.reconstructed_grid.notna(); oa=v.original_accepted
    diff=v[(ra!=oa)|(ra&oa&(v.reconstructed_wrong!=v.original_wrong))]
    diff.to_csv(out/'e3_adaptive_discrepancies.csv',index=False)
    summary=dict(records=len(df),resolved=len(v),original_accepted=int(oa.sum()),original_wrong=int(v.original_wrong.sum()),reconstructed_accepted=int(ra.sum()),reconstructed_wrong=int(v.reconstructed_wrong.sum()),decision_discrepancies=len(diff),note='Original decisions recovered from archived benchmark results, not regenerated missing nodes.')
    (out/'e3_adaptive_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));print(diff.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();recover(a.root,a.archive,a.out)
