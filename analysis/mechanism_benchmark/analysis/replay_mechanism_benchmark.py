"""Recompute archived quadrature and paired timing statistics; no model execution."""
import argparse, csv, hashlib, json, math, re, tarfile
from pathlib import Path
from collections import defaultdict
import numpy as np

def load(p):
    with tarfile.open(p) as t:
        return {m.name:json.load(t.extractfile(m)) for m in t if m.isfile() and m.name.endswith('.json')}
def write_csv(p, rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def near(a,b):
    assert math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-9),(a,b)
def lookup(nodes,t):
    if t in nodes:return nodes[t]
    k=min(nodes,key=lambda x:abs(x-t));assert abs(k-t)<2e-15,(k,t);return nodes[k]
def integrate(nodes,a,b,n,mode):
    x,w=np.polynomial.legendre.leggauss(n)
    keys=('H_total','GGN','H_residual','slope') if mode=='e35' else ('H','GGN','R','H_unweighted')
    q=dict.fromkeys(keys,0.)
    for xx,ww in zip(x,w):
        t=float(a+(b-a)*((xx+1)/2)) if mode=='e35' else float((a+b)/2+(b-a)/2*xx)
        z=lookup(nodes,t); wt=float((b-a)*ww/2)
        for k in keys:
            q[k]+=wt*(z['H'] if k=='H_unweighted' else z[k])*(1 if k in ('slope','H_unweighted') else 1-t)
    return q

def mechanism(root,out):
    paths={}; records=[]
    p=root/'E3_5ef_Complete_20261213T094350Z.tar.gz'; d=load(p)
    for prefix in ['E3_5e_OvernightClosure_v1','E3_5f_TargetedClosure_v1']:
        for member,x in sorted(d.items()):
            if not re.fullmatch(prefix+r'/results/GPU\d+\.json',member):continue
            stem=member[:-5]
            for ray,r in x['results'].items():
                node_member=stem+'_'+ray+'.nodes.json'; nodes={float.fromhex(t):z for t,z in d[node_member].items()}
                keys=('H_total','GGN','H_residual','slope'); q=dict.fromkeys(keys,0.); e=q.copy()
                for leaf in r['leaves']:
                    lo=integrate(nodes,leaf['a'],leaf['b'],4,'e35');hi=integrate(nodes,leaf['a'],leaf['b'],8,'e35')
                    for k in keys:
                        near(lo[k],leaf['lo'][k]);near(hi[k],leaf['hi'][k]);q[k]+=hi[k];e[k]+=abs(hi[k]-lo[k])
                for k in keys:near(q[k],r['integrals'][k]);near(e[k],r['estimated_errors'][k])
                D=r['CE_endpoint']-r['CE_clean'];L=r['clean_slope'];near(D,r['D_A']);N=D-L
                th=min(5e-5,.02*max(abs(N),1e-4));ts=min(5e-5,.02*max(abs(D),1e-4));tg=min(5e-5,.02*max(abs(q['GGN']),1e-4))
                ok=abs(q['H_total']-N)<=th and abs(q['slope']-D)<=ts and e['H_total']<=th and e['H_residual']<=th and e['GGN']<=tg and e['slope']<=ts
                assert ok==r['numeric_strict_closure']
                row=dict(case=x['case'],ray=ray,D=D,L=L,IG=q['GGN'],IR=q['H_residual'],closure=abs(q['H_total']-N)/abs(N),strict=ok,nodes=len(nodes),source_archive=p.name,source_member=member,node_source=node_member)
                paths[(x['case'],ray)]=row
    assert len(paths)==16
    p=root/'E5_3_Complete_20261213T225508Z.tar.gz';d=load(p)
    for member,x in sorted(d.items()):
        if not re.search(r'/results/GPU\d+/final\.json$',member):continue
        stem=member.rsplit('/',1)[0];nodes={z['t']:z for n,z in d.items() if n.startswith(stem+'/node_') and n.count('/')==member.count('/')}
        r=x['last_complete_partition'];m=x['meta']; q=dict.fromkeys(r['sum'],0.);e=0.
        for a,b,depth,err in x['history'][-1]['segments']:
            lo=integrate(nodes,a,b,4,'e53');hi=integrate(nodes,a,b,8,'e53');er=max(abs(hi[k]-lo[k]) for k in ('H','GGN','R'));near(er,err);e+=er
            for k in q:q[k]+=hi[k]
        for k in q:near(q[k],r['sum'][k])
        near(e,r['est_error']);D=m['endpoint_A']-m['clean_A'];L=m['L'];near(D,m['D']);N=D-L
        ok=e<=r['tolH'] and abs(N-q['H'])<=r['tolH'] and abs(m['slope_at_1']-L-q['H_unweighted'])<=r['tolS'];assert ok==(x['status']=='PASS')
        paths[(m['case'],m['ray'])]=dict(case=m['case'],ray=m['ray'],D=D,L=L,IG=q['GGN'],IR=q['R'],closure=abs(q['H']-N)/abs(N),strict=ok,nodes=len(nodes),source_archive=p.name,source_member=member,node_source=stem+'/node_*.json')
    assert len(paths)==22
    rows=list(paths.values());write_csv(out/'data/mechanism_paths.csv',rows)
    pairs=[]
    for (c,r),f in paths.items():
        if c=='moco' and r=='H_native':s=paths[c,'L_native']
        elif r.startswith(('Full','full')):s=paths[c,'S1_'+r.split('_')[-1]]
        else:continue
        dl=f['L']-s['L'];ig=f['IG']-s['IG'];P=dl+ig;B=f['IR']-s['IR'];D=f['D']-s['D']
        pairs.append(dict(case=c,full=r,baseline=s['ray'],delta_L=dl,delta_IG=ig,P=P,B=B,d=D,negative_B_over_P=-B/P,both_strict=f['strict'] and s['strict']))
    write_csv(out/'results/mechanism_contrasts.csv',pairs)
    return dict(paths=len(rows),strict=sum(r['strict'] for r in rows),contrasts=len(pairs))

def benchmark(root,out):
    rows=[]
    for cohort,name in [('11','DECOUPLING_P5B_Controlled_Main_Complete_20261220T110517Z.tar.gz'),('6','DECOUPLING_P5B_EXT_Controlled_Main_Complete_20261220T130415Z.tar.gz')]:
        for member,x in load(root/name).items():
            if x.get('schema') not in ('P5B_unit_v1','P5B_EXT_unit_v1') or x.get('phase')!='main':continue
            for p in x['pairs']:
                a,b=sorted((m['original_frozen_benchmark'] for m in p['methods']),key=lambda m:m['method']);assert a['method']=='Adaptive-A' and b['method']=='Adaptive-B';assert b['counts']['hvp']==0
                rows.append(dict(cohort=cohort,model=x.get('model',x.get('case')),image=x['index'],path=x['path'],calibration=x['metric'],session=x['session_id'],order=p['order'],reference_status=x['reference_status'],seconds_A=a['seconds'],seconds_B=b['seconds'],bytes_A=a['incremental_peak_bytes'],bytes_B=b['incremental_peak_bytes'],grid_A=json.dumps(a['n']),grid_B=json.dumps(b['n']),hvp_A=a['counts']['hvp'],hvp_B=b['counts']['hvp'],source_archive=name,source_member=member,source_result_sha256=x['source_result_sha256']))
    assert len(rows)==4352
    write_csv(out/'data/benchmark_pairs.csv',rows)
    grouped=defaultdict(list)
    for r in rows:grouped[(r['cohort'],r['model'],r['image'],r['calibration'])].append(r)
    cases=[]
    for (cohort,model,img,cal),rr in sorted(grouped.items()):
        assert len(rr)==4 and {(r['session'],r['order']) for r in rr}=={('s1','AB'),('s1','BA'),('s2','AB'),('s2','BA')};assert len({r['path'] for r in rr})==1
        cases.append(dict(cohort=cohort,model=model,image=img,calibration=cal,speedup=math.exp(np.mean([math.log(r['seconds_A']/r['seconds_B']) for r in rr])),B_faster_all=all(r['seconds_A']>r['seconds_B'] for r in rr),median_A_seconds=float(np.median([r['seconds_A'] for r in rr])),median_B_seconds=float(np.median([r['seconds_B'] for r in rr])),median_A_bytes=float(np.median([r['bytes_A'] for r in rr])),median_B_bytes=float(np.median([r['bytes_B'] for r in rr]))))
    assert len(cases)==1088
    write_csv(out/'results/benchmark_cases.csv',cases)
    report={}
    for cohort in ['11','6','all']:
        cc=[r for r in cases if cohort=='all' or r['cohort']==cohort];rr=[r for r in rows if cohort=='all' or r['cohort']==cohort]; imgs=sorted({r['image'] for r in cc}); mat=np.array([[r['speedup'] for r in cc if r['image']==i] for i in imgs]);assert len(imgs)==32
        rng=np.random.default_rng(20261227); bs=[]
        for _ in range(100):bs.extend(np.median(mat[rng.integers(0,len(imgs),(100,len(imgs)))].reshape(100,-1),axis=1))
        report[cohort]=dict(cases=len(cc),pairs=len(rr),median_speedup=float(np.median(mat)),bootstrap_ci=np.quantile(bs,[.025,.975]).tolist(),B_faster_pairs=sum(r['seconds_A']>r['seconds_B'] for r in rr),median_A_seconds=float(np.median([r['median_A_seconds'] for r in cc])),median_B_seconds=float(np.median([r['median_B_seconds'] for r in cc])),median_A_GiB=float(np.median([r['median_A_bytes'] for r in cc]))/2**30,median_B_GiB=float(np.median([r['median_B_bytes'] for r in cc]))/2**30)
    return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('archives',type=Path);ap.add_argument('output',type=Path);args=ap.parse_args();out=args.output
    for p in ['data','results']:(out/p).mkdir(parents=True,exist_ok=True)
    report={'mechanism':mechanism(args.archives,out),'benchmark':benchmark(args.archives,out),'bootstrap_seed':20261227}
    names={r['source_archive'] for f in ['mechanism_paths.csv','benchmark_pairs.csv'] for r in csv.DictReader((out/'data'/f).open())}
    report['source_sha256']={n:hashlib.file_digest((args.archives/n).open('rb'),'sha256').hexdigest() for n in sorted(names)}
    (out/'results/replay_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
