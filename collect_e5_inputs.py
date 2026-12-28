#!/usr/bin/env python3
"""Collect exact E5 primary NPY inputs from the original runtime; no GPU work."""
import argparse, hashlib, json, os, tarfile, tempfile, io
from pathlib import Path
import numpy as np
PIN="3a089bd69fd5638d639f1b1b70b05d99ac7af6f29425f4306fef7f18e98ae5d4"
sha=lambda b:hashlib.sha256(b).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--preflight',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
root=a.preflight.resolve(); manifest=(root/'runtime_manifest.json').read_bytes()
if sha(manifest)!=PIN:raise ValueError('Original manifest hash mismatch')
models=[s for s in json.loads(manifest)['models'] if s['role']=='primary']; assert len(models)==18
records=[]; payload={}
for s in models:
    assert not s['pending'] and len(s['rays'])==6
    for role,r in s['rays'].items():
        rel=Path(r['path']); f=(root/rel).resolve(); assert root in f.parents and not rel.is_absolute()
        b=f.read_bytes(); assert sha(b)==r['sha256'],str(rel)
        v=np.load(io.BytesIO(b),allow_pickle=False); assert v.dtype==np.float32 and v.shape==(s['dimension'],) and np.isfinite(v).all(),str(rel)
        assert sha(v.tobytes())==r['float32_sha256'],str(rel)
        name=rel.as_posix(); assert name not in payload; payload[name]=b
        records.append(dict(model=s['name'],role=role,file=name,sha256=sha(b),raw_sha256=sha(v.tobytes()),bytes=len(b)))
    print('PASS',s['name'],flush=True)
assert len(records)==108
with tempfile.NamedTemporaryFile(dir=a.output.parent,prefix='e5_inputs_',suffix='.partial',delete=False) as f:tmp=Path(f.name)
try:
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        payload['collection_report.json']=(json.dumps({'manifest_sha256':PIN,'files':records},indent=2)+'\n').encode()
        for name,b in payload.items():
            m=tarfile.TarInfo(name);m.size=len(b);t.addfile(m,io.BytesIO(b))
    with tarfile.open(tmp,'r:gz') as t:
        assert set(t.getnames())==set(payload)
        for m in t:assert sha(t.extractfile(m).read())==sha(payload[m.name]),m.name
    os.link(tmp,a.output)
finally:tmp.unlink(missing_ok=True)
print('PASS',a.output.name,len(records),a.output.stat().st_size,sha(a.output.read_bytes()))
