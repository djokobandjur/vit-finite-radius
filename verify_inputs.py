#!/usr/bin/env python3
"""Verify the bundled source, result and positional input bytes without GPU access."""
from pathlib import Path
import hashlib, csv, json, sys
R=Path(__file__).resolve().parent
if sys.flags.optimize: raise SystemExit('Do not use Python -O')
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
count=0
for line in (R/'SHA256SUMS').read_text().splitlines():
    h,n=line.split('  ',1); p=R/n
    if not p.is_file() or sha(p)!=h: raise SystemExit('FAIL '+n)
    count+=1
rows=list(csv.DictReader((R/'inputs/positional_index.csv').open()))
assert len(rows)==200
for r in rows:
    p=R/r['path']; assert p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],r['path']
print(json.dumps({'status':'PASS','manifest_files':count,'positional_inputs':len(rows),'external_e6_tensors_not_checked':72,'gpu_execution_performed_by_this_check':False},indent=2))
