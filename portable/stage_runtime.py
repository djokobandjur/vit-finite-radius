#!/usr/bin/env python3
"""Stage the pinned external runtime archive, excluding historical logs."""
import argparse, hashlib, json, tarfile, tempfile, os
from pathlib import Path
PIN = '3c4ccbb31cd78b25a9710553ef70527065b72712a57989012440c591cbbb1c3a'
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def stage(archive, dest):
    if sha(archive) != PIN: raise ValueError('Archive SHA-256 mismatch')
    if dest.exists(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        w=Path(tmp)/'runtime'; w.mkdir()
        with tarfile.open(archive,'r:gz') as t:
            members=t.getmembers(); names=[m.name for m in members]
            if len(names)!=len(set(names)): raise ValueError('Duplicate archive members')
            report=json.load(t.extractfile('collection_report.json'))
            expected={r['file']:r for r in report['files']}
            if len(expected)!=len(report['files']) or set(names)!=set(expected)|{'collection_report.json','environment.json'}: raise ValueError('Unexpected inventory')
            n=0
            for m in members:
                p=Path(m.name)
                if not m.isfile() or p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe member')
                if m.name not in expected: continue
                b=t.extractfile(m).read(); r=expected[m.name]
                if len(b)!=r['bytes'] or hashlib.sha256(b).hexdigest()!=r['sha256']: raise ValueError('Member mismatch: '+m.name)
                if p.parts[:2]==('rope_vit_vendor','logs'): continue
                dst=w/p; dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes(b); n+=1
            for tag,version in [('timm_1_0_19','1.0.19'),('timm_1_0_22','1.0.22'),('timm_0_3_2','0.3.2')]:
                if (w/tag/'timm/version.py').read_text().strip()!=f"__version__ = '{version}'": raise ValueError('Version mismatch')
        if dest.exists(): raise FileExistsError(dest)
        os.rename(w,dest)
    return dict(archive_sha256=PIN,verified=len(expected),staged=n,excluded_logs=len(expected)-n,status='STAGED_NOT_GPU_TESTED')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('--archive',type=Path,required=True); a.add_argument('--dest',type=Path,required=True); x=a.parse_args(); print(json.dumps(stage(x.archive,x.dest),indent=2))
