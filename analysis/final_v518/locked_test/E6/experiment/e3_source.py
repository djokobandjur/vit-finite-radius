#!/usr/bin/env python3
"""Pin the existing E3 pilot image list (first 256) without any model evaluation.

Give the actual E3 manifest; no synthetic replacement and no E5/E6 reuse.
"""
import argparse
from pathlib import Path
from core import HERE,sha,read,save_json

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--key',default='E3');ap.add_argument('--out',default=str(HERE/'source/E3_pilot_256.json'));a=ap.parse_args()
 p=Path(a.manifest);assert p.exists()
 v=read(p);assert isinstance(v,dict) and a.key in v
 rows=v[a.key][:256];assert len(rows)==256
 acl=read(HERE/'source/A_C_samples.json');prior={x['path'] for k in ('A','C') for x in acl['splits'][k]}
 assert len({r['path'] for r in rows})==256 and not {r['path'] for r in rows}&prior
 save_json(a.out,dict(E3=rows,source_manifest=str(p),source_sha256=sha(p),chosen='first 256 in recorded E3 ordering'))
 print('E3_PILOT_MANIFEST_PINNED',a.out,'source sha',sha(p),flush=True)
if __name__=='__main__':main()
