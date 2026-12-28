#!/usr/bin/env python3
"""Verify locally supplied model files by byte identity, not by model name."""
import argparse,csv,hashlib,json,re,sys
from pathlib import Path
R=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bindings',type=Path);p.add_argument('--template',type=Path);a=p.parse_args()
    rows=list(csv.DictReader((R/'model_checkpoints.csv').open()));pins=sorted({r['sha256'] for r in rows})
    if a.template:
        with a.template.open('x') as f:json.dump({h:None for h in pins},f,indent=2);f.write('\n')
    bindings=json.loads(a.bindings.read_text()) if a.bindings else {}
    if set(bindings)-set(pins):raise ValueError('Unknown checkpoint digest in bindings')
    results={}
    for h in pins:
        x=bindings.get(h)
        if not x:results[h]='MISSING';continue
        f=Path(x).expanduser()
        if not f.is_absolute():f=a.bindings.resolve().parent/f
        if not f.is_file():results[h]='MISSING';continue
        with f.open('rb') as fh:actual=hashlib.file_digest(fh,'sha256').hexdigest()
        results[h]='PASS' if actual==h else 'MISMATCH'
    from collections import Counter
    summary=dict(Counter(results.values()));print(json.dumps({'unique_file_digests':len(pins),'counts':summary,'bindings':results,'all_verified':all(v=='PASS' for v in results.values())},indent=2));return 0 if all(v=='PASS' for v in results.values()) else 2
if __name__=='__main__':sys.exit(main())
