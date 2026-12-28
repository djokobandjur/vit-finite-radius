"""Extract contrasts at stored dyadic positions from original archives, with source member hashes.
Run from any directory: python extract_nodes.py --panel E2_11 --archives PATH --out PATH.
The E3 archive may be supplied as its two original split parts.
"""
import argparse, hashlib, tarfile, re, gzip, csv, io, itertools, subprocess
from pathlib import Path
import pandas as pd
import orjson
ROOT=Path(__file__).resolve().parents[1]
ARCHIVES={'E2_11':'DECOUPLING_P42_P5A_Original_Results_20261220.tar.gz','E3_11':'DECOUPLING_P41_Full_E3_Originals.tar.gz','E2_6':'DECOUPLING_P43_E2_Six_Checkpoint_Frozen_Complete_20261218T094332Z.tar.gz','E4_6':'DECOUPLING_E4_New6_Complete_20261222T205014Z.tar.gz','E4_11':'DECOUPLING_E4_Known11_Complete_20261225T055909Z.tar.gz'}

def extract(panel, folder, out):
    early=panel.startswith('E4')
    p=ROOT/('e4/data/'+panel+'.csv.gz' if early else 'e2_e3_e6/data/positional/'+panel+'.csv')
    base=pd.read_csv(p,float_precision='round_trip').set_index('source_member',verify_integrity=True)
    paths={s.replace('/result.json','/02_B.json') if early else s:s for s in base.index}
    archive=folder/ARCHIVES[panel]; proc=None
    if archive.exists(): t=tarfile.open(archive,'r|gz')
    else:
        parts=sorted(folder.glob(archive.name+'.part*')); assert panel=='E3_11' and len(parts)==2
        proc=subprocess.Popen(['cat',*map(str,parts)],stdout=subprocess.PIPE);t=tarfile.open(fileobj=proc.stdout,mode='r|gz')
    rows=[];seen=set()
    with t:
        for m in t:
            if not m.isfile() or m.name not in paths:continue
            s=paths[m.name]; assert s not in seen;seen.add(s); ref=base.loc[s]
            b=t.extractfile(m).read(); h=hashlib.sha256(b).hexdigest(); z=orjson.loads(b)
            r=dict(model=ref.model,image_index=int(ref.image_index),calibration=ref.calibration,source_sha256=h)
            if early:
                assert h==ref.B_sha256
                ns={(x['ray'],x['t']):x for x in z['B']['observed_nodes']}
                for i,t0 in [(0,0),(4,.25),(8,.5),(12,.75)]:
                    for k in ['CE','L','G']:r[f'{k}{i}']=ns[1,t0][k]-ns[0,t0][k]
                r.update(L2=ref.L1,H0=ref.H0,H8=ref.H3,R0=ref.H0-ref.G0,R8=ref.H3-ref.G3,clean_ce=ref.clean_ce,grid=max(ref.S1_n,ref.Full_n))
            else:
                rr=z['reference']; ns=[{x['t']:x for x in q['nodes']} for q in rr]
                assert abs(float(z['D'])-ref.d)<1e-12
                for i in range(17):
                    t0=i/16
                    for k,v in [('CE','CE'),('L','grad'),('G','G'),('R','R_HVP'),('H','H')]:
                        r[f'{k}{i}']=ns[1][t0][v]-ns[0][t0][v]
                r.update(clean_ce=ns[0][0]['CE'],grid=max(q['n'] for q in rr))
                for K in (2,4,8,16,32,64):
                    if all(j/K in x for x in ns for j in range(K)):
                        r[f'Q{K}']=r['L0']+sum((1-j/K)*(ns[1][j/K]['G']-ns[0][j/K]['G'])*(1 if j==0 else (4 if j%2 else 2))/(3*K) for j in range(K))
            assert abs(r['L0']-ref.L0)<1e-12 and abs(r['L8']-ref.m1)<1e-12
            rows.append(r)
    if proc: assert proc.wait()==0
    assert len(rows)==len(base),(panel,len(rows),len(base),list(set(base.index)-seen)[:3])
    out.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).sort_values(['model','image_index','calibration']).to_csv(out/(panel+'_nodes.csv.gz'),index=False,compression={'method':'gzip','mtime':0}); print(panel,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archives',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--panel',choices=ARCHIVES,required=True);a=p.parse_args();extract(a.panel,a.archives,a.out)
