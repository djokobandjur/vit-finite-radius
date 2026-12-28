#!/usr/bin/env python3
"""Extract the E4 production comparisons, excluding pilot records; verify chained receipts."""
import argparse, collections, csv, hashlib, json, math, pathlib, re, tarfile
import numpy as np

def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):return math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-9)
def extract(p,panel):
    root={'E4_6':'DECOUPLING_E4_Progressive_v1_results','E4_11':'DECOUPLING_E4_Known11_Progressive_v1_results'}[panel]
    pattern=re.compile(rf'^{root}/([^/]+)/E4/\1/(\d{{4}})_(raw|centered)/(01_early|02_B|03_reference|result)\.json$')
    groups={}; regular=0
    with tarfile.open(p,'r|gz') as tar:
        for m in tar:
            if not m.isfile():continue
            regular+=1
            match=pattern.match(m.name)
            if not match:continue
            model,idx,cal,kind=match.groups(); b=tar.extractfile(m).read(); k=(model,int(idx),cal)
            g=groups.setdefault(k,{})
            assert kind not in g,(k,kind)
            g[kind]=(json.loads(b),sha(b))
    rows=[]
    for (model,idx,cal),g in sorted(groups.items()):
        assert set(g)=={'01_early','02_B','03_reference','result'},(model,idx,cal,set(g))
        a,ah=g['01_early']; b,bh=g['02_B']; r,rh=g['03_reference']; z,zh=g['result']
        assert b['previous']==ah and r['previous']==bh and z['receipts']=={'01_early.json':ah,'02_B.json':bh,'03_reference.json':rh}
        assert (z['model'],z['index'],z['metric'])==(model,idx,cal)
        assert a['key']['model']==model and a['key']['metric']==cal and a['key']['manifest_sha256']==z['manifest']
        s,f=r['refs']; d=f['D']-s['D']; P=f['L']+f['IG']-s['L']-s['IG']; assert close(d,r['D']) and close(P,r['P'])
        resolved=all(x['status']=='PASS' for x in (s,f)); assert resolved==(z['status']=='PASS'),(z['status'],s['status'],f['status'])
        h=a['features']; L0=h['L0']; G0=h['G0']; P0=L0+G0/2; assert close(P0,a['P0']); m1=h['L3']
        nodes={(x['ray'],x['t']):x for x in b['B']['observed_nodes']}
        assert close(m1,nodes[1,.5]['L']-nodes[0,.5]['L'])
        L75=nodes[1,.75]['L']-nodes[0,.75]['L']; m2=(h['L2']+L75)/2
        dh=None
        if (0,.5) in nodes and (1,.5) in nodes:dh=nodes[1,.5]['CE']-nodes[0,.5]['CE']
        row=dict(panel=panel,model=model,image_index=idx,calibration=cal,image_path=a['key']['image_id'],manifest_sha256=z['manifest'],resolved=resolved,d=d,P=P,P0=P0,PH=L0+h['H0']/2,m1=m1,m2=m2,L0=L0,G0=G0,L75=L75,d_half=dh,quadratic_half=(dh+m1/2+h['H3']/8) if dh is not None else None,check=abs(4*(m2-m1)/3)<abs(m1),status=z['status'],S1_D=s['D'],Full_D=f['D'],S1_IG=s['IG'],Full_IG=f['IG'],S1_IR=s['IR'],Full_IR=f['IR'],S1_n=s['n'],Full_n=f['n'],S1_closure=s['closure'],Full_closure=f['closure'],early_sha256=ah,B_sha256=bh,reference_sha256=rh,result_sha256=zh,candidate_sha256=a['candidate'],source_member=f'{root}/{model}/E4/{model}/{idx:04d}_{cal}/result.json')
        for k,v in h.items():row[k]=v
        for k,v in a['scores'].items():row[k+'_risk']=v['risk'];row[k+'_retain']=v['retain']
        for k,v in z['pins'].items():row['pin_'+k]=v
        rows.append(row)
    nmodels=6 if panel=='E4_6' else 11
    assert len(rows)==nmodels*2048
    by=collections.defaultdict(list)
    for r in rows:by[r['model']].append(r)
    assert len(by)==nmodels
    base=None
    for model,rr in by.items():
        assert {(r['image_index'],r['calibration']) for r in rr}=={(i,c) for i in range(1024) for c in ('raw','centered')}
        paths={(r['image_index'],r['image_path']) for r in rr};assert len(paths)==1024
        assert len({r['image_path'] for r in rr})==1024
        if base is None:base=paths
        else:assert base==paths
        for k in [k for k in rr[0] if k.startswith('pin_')]:assert len({r[k] for r in rr})==1
    return rows,regular

def metrics(rows):
    d=np.array([r['d'] for r in rows]); res=np.array([r['resolved'] for r in rows]);n=len(rows);out={'n':n,'resolved':int(res.sum()),'unresolved':int((~res).sum())}
    for key in ['P0','PH','P','L0','m1','m2','d_half','quadratic_half']:
        a=np.array([r[key] if r[key] is not None else np.nan for r in rows]);mask=np.isfinite(a)&(res if key=='P' else True)
        out[key]={'n':int(mask.sum()),'wrong':int(((a*d<=0)&mask).sum())}
    keep=np.array([r['check'] for r in rows]);err=np.array([r['m1'] for r in rows])*d<=0
    margin=np.argsort(-np.abs([r['m1'] for r in rows]),kind='stable')[:keep.sum()]
    out['check']={'kept':int(keep.sum()),'wrong':int((keep&err).sum()),'margin_wrong':int(err[margin].sum())}
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('panel',choices=['E4_6','E4_11']);ap.add_argument('archive',type=pathlib.Path);ap.add_argument('out',type=pathlib.Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows,nfiles=extract(a.archive,a.panel)
    import gzip
    with gzip.open(a.out/(a.panel+'.csv.gz'),'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    out={'source':a.archive.name,'sha256':digest(a.archive),'regular_files':nfiles,'receipt_checks':len(rows)*3,'summary':metrics(rows),'by_model':{m:metrics([r for r in rows if r['model']==m]) for m in sorted({r['model'] for r in rows})}}
    (a.out/(a.panel+'_summary.json')).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='by_model'},indent=2),flush=True)
if __name__=='__main__':main()
