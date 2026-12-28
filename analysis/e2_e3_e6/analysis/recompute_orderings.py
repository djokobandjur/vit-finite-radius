#!/usr/bin/env python3
"""Recompute finite-radius ordering summaries from original result archives; no model execution."""
import argparse, collections, csv, hashlib, json, math, pathlib, re, tarfile
import orjson
def load(f):
    b=f.read()
    try: return orjson.loads(b)
    except orjson.JSONDecodeError: return json.loads(b)

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def wrong(x,d): return int(x*d<=0)
def summary(rows):
    n=len(rows); keys=['P0','m1','m2','P','PH','m3']; out={'n':n,'resolved':sum(r['resolved'] for r in rows)}
    for key in keys:
        use=[r for r in rows if r.get(key) is not None and (key!='P' or r['resolved'])]
        if use: out[key]={'n':len(use),'wrong':sum(wrong(r[key],r['d']) for r in use)}
    keep=[r for r in rows if r.get('m2') is not None and abs(4*(r['m2']-r['m1'])/3)<abs(r['m1'])]
    out['check']={'kept':len(keep),'wrong':sum(wrong(r['m1'],r['d']) for r in keep)}
    return out

def pos_rows(p,panel):
    seen={}; duplicates=0; pattern=re.compile(r'/(full(?:/\.legacy_staging)?)/(\d+)_(raw|centered)\.json$')
    with tarfile.open(p,'r:') as tar:
        for m in tar:
            match=pattern.search(m.name)
            if not match or not m.isfile():continue
            a=load(tar.extractfile(m)); model=m.name[:match.start()].split('/')[-1]; origin,i,cal=match.groups(); k=(model,int(i),cal)
            s,f=a['reference']; d=f['D']-s['D']; P=f['L']+f['IG']-s['L']-s['IG']; assert math.isclose(d,a['D'],abs_tol=1e-12) and math.isclose(P,a['P'],abs_tol=1e-12)
            sn={v['t']:v for v in s['nodes']}; fn={v['t']:v for v in f['nodes']}
            def delta(t,k):return fn[t][k]-sn[t][k] if t in sn and t in fn else None
            L0=delta(0,'grad'); G0=delta(0,'G'); R0=delta(0,'R_HVP'); m1=delta(.5,'grad'); l25=delta(.25,'grad'); l75=delta(.75,'grad'); assert None not in [L0,G0,R0,m1,l25,l75]
            r=dict(panel=panel,model=model,image_index=int(i),calibration=cal,image_path=a['path'],resolved=a['status']=='PASS',d=d,P=P,P0=L0+G0/2,PH=L0+(G0+R0)/2,m1=m1,m2=(l25+l75)/2,m3=(8*delta(.125,'grad')+11*m1+8*delta(.875,'grad'))/27 if delta(.125,'grad') is not None and delta(.875,'grad') is not None else None,L0=L0,G0=G0,R0=R0,d_half=delta(.5,'CE')-delta(0,'CE'),source_member=m.name)
            if k in seen:
                duplicates+=1; old=seen[k]; assert all(old[x]==r[x] for x in r if x!='source_member'),(panel,k)
                if origin!='full':continue
            seen[k]=r
    print(panel,'unique',len(seen),'duplicates',duplicates,flush=True);return list(seen.values())

def weight_rows(p):
    rows=[]; keys=set()
    with tarfile.open(p,'r:') as tar:
        for m in tar:
            if '/main/' not in m.name or not re.search(r'/cases/\d+_(layer|output)\.json$',m.name):continue
            a=load(tar.extractfile(m)); s,f=sorted(a['rows'],key=lambda r:r['ray']=='Full'); assert s['ray']=='S1' and f['ray']=='Full'
            assert all(s[k]==f[k] for k in ['model','group','image_id','calibration']); factor=a['identity']['factor']; k=(factor,s['model'],s['group'],s['image_id'],s['calibration']); assert k not in keys;keys.add(k)
            delta=lambda k:f[k]-s[k];d=delta('CE1')-delta('CE0');L0=delta('L0');m1=delta('L50');m2=(delta('L25')+delta('L75'))/2;m3=(8*delta('L125')+11*m1+8*delta('L875'))/27; P=L0+(delta('G0')+3*delta('G25')+delta('G50')+delta('G75'))/12
            r=dict(panel='E6',model=s['model'],group=s['group'],factor=factor,image_id=s['image_id'],image_path=a['path'],calibration=s['calibration'],resolved=True,d=d,P=P,P0=L0+delta('G0')/2,m1=m1,m2=m2,m3=m3,L0=L0,G0=delta('G0'),d_half=delta('CE50')-delta('CE0'),source_member=m.name)
            rows.append(r)
    print(p.name,len(rows),flush=True);return rows

def write_csv(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r));
    with open(p,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


if __name__ == '__main__':
    import gzip, shutil, tempfile
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('panel',choices=['E2_6','E2_11','E3_11','E6']); ap.add_argument('archive',type=pathlib.Path); ap.add_argument('out',type=pathlib.Path); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    def run(p):
        rows=weight_rows(p) if args.panel=='E6' else pos_rows(p,args.panel)
        write_csv(args.out/(args.panel+'.csv'),rows)
        grouped=collections.defaultdict(list)
        for r in rows:grouped[args.panel if args.panel!='E6' else f"E6_{r['group']}_{r['factor']}"].append(r)
        result={k:summary(v) for k,v in grouped.items()}
        (args.out/(args.panel+'_summary.json')).write_text(json.dumps({'source':args.archive.name,'sha256':digest(args.archive),'results':result},indent=2)+'\n')
        print(json.dumps(result,indent=2))
    if args.archive.suffix=='.tar':run(args.archive)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/'source.tar'
            with gzip.open(args.archive,'rb') as i,p.open('wb') as o:shutil.copyfileobj(i,o,1024*1024)
            run(p)
