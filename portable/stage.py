#!/usr/bin/env python3
"""Restore pinned inputs to a separate local workspace; no GPU and no downloads."""
import argparse, csv, hashlib, json, shutil, sys, tarfile
from pathlib import Path
from collections import defaultdict, Counter
R = Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rel(s):
    p=Path(s)
    if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe relative path')
    return p
def put(root, name, data, pin):
    p=root/rel(name)
    if hashlib.sha256(data).hexdigest()!=pin: raise ValueError(f'Source mismatch: {name}')
    if p.exists():
        if sha(p)!=pin: raise ValueError(f'Existing file differs: {name}')
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(data)
    return p

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--workspace',type=Path,required=True);a.add_argument('--archives',type=Path,required=True);a.add_argument('--e6-archives',type=Path);a.add_argument('--report',type=Path,required=True);args=a.parse_args()
    w=args.workspace.resolve(); ar=args.archives.resolve()
    if w==R or w in R.parents or R in w.parents: raise ValueError('Workspace must be outside repository')
    if w.exists() and not (w/'.fr_workspace').is_file():raise ValueError('Use a new workspace')
    w.mkdir(parents=True,exist_ok=True);(w/'.fr_workspace').touch()
    counts=Counter(); missing=[]; groups=defaultdict(list)
    for s in read(R/'experiments/source_registry.json'):
        src=R/'experiments'/rel(s['file']); dest=Path(s['file']).relative_to('experiments')
        put(w,dest,src.read_bytes(),s['included_sha256']);counts['included_sources']+=1
    for s in read(R/'experiments/local_only_sources.json')+read(R/'registry/recovered_runtime_sources.json')['files']:
        groups[s['archive']].append(s)
    for archive,rows in groups.items():
        p=ar/rel(archive)
        if not p.is_file():missing.extend('external:'+s['destination'] for s in rows);continue
        if archive=='FR_missing_sources.tar.gz' and sha(p)!=read(R/'registry/recovered_runtime_sources.json')['archive_sha256']:raise ValueError('Runtime archive mismatch')
        needed={s['member']:s for s in rows}
        with tarfile.open(p,'r|gz') as t:
            for m in t:
                if m.name in needed:
                    s=needed.pop(m.name)
                    if not m.isfile():raise ValueError('Not a regular archive member')
                    put(w,s['destination'],t.extractfile(m).read(),s['sha256']);counts['external_sources']+=1
        missing.extend('external:'+s['destination'] for s in needed.values())
    registry=list(csv.DictReader((R/'registry/perturbation_registry.csv').open()))
    keys={(r['panel'],r['model'],r['role']):r for r in registry if r['panel']!='e6'}
    for s in csv.DictReader((R/'inputs/positional_index.csv').open()):
        r=keys.pop((s['panel'],s['model'],s['role']))
        if r['tensor_file_sha256']!=s['sha256'] or r['file_bytes']!=s['bytes']:raise ValueError('Vector registry mismatch')
        dest=rel(r['archive_member'])
        if s['panel']=='e5':dest=Path('DECOUPLING_E5A_Preflight_v0.6')/dest
        put(w,dest,(R/rel(s['path'])).read_bytes(),s['sha256']);counts['positional_vectors']+=1
    if keys:raise ValueError('Incomplete positional registry')
    # Copy exact, small E5 model configuration and backend bytes by digest from the supplied source archive.
    deps=list(csv.DictReader((R/'registry/e5_model_dependencies.csv').open()))
    needed=set()
    # CSV field names are inspected from the original registry, not inferred from paths.
    for r in deps:
        if r['role']!='checkpoint':needed.add(r['sha256'])
    p=ar/'E5A_Targeted_Sources.tar.gz'
    if p.is_file():
        with tarfile.open(p,'r|gz') as t:
            for m in t:
                if not m.isfile() or m.size>2_000_000 or not m.name.endswith(('.py','.json','.yaml','.yml')):continue
                b=t.extractfile(m).read();h=hashlib.sha256(b).hexdigest()
                if h in needed:
                    put(w,'pinned_model_sources/'+h,b,h);needed.remove(h);counts['unique_model_sources']+=1
    missing.extend('model_source:'+h for h in sorted(needed))
    if args.e6_archives:
        for line in (R/'registry/E6_Archives.sha256').read_text().splitlines():
            h,n=line.split(maxsplit=1);p=args.e6_archives/rel(n)
            if not p.is_file():missing.append('e6_archive:'+n);continue
            if sha(p)!=h:raise ValueError('E6 archive hash mismatch: '+n)
            counts['e6_archives_verified']+=1
    else:missing.append('E6 archives not supplied for local rehash')
    report={'status':'STAGED_WITH_EXTERNAL_REQUIREMENTS','counts':dict(counts),'missing':missing,'gpu_ready':False,'remaining':['Original model checkpoint bytes','Complete vendor/runtime code trees','Local ImageNet validation data','GPU execution of portable adapters']}
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
    if sys.flags.optimize:raise SystemExit('Do not run Python -O')
    main()
