"""Verify the archived decisions and the single stored-node coverage gap."""
from pathlib import Path
import csv,gzip,json,hashlib,math
H=Path(__file__).resolve().parent
with gzip.open(H/'e3_adaptive_original.csv.gz','rt') as f: rows=list(csv.DictReader(f))
assert len(rows)==11264
assert len({(r['model'],r['image_index'],r['calibration']) for r in rows})==len(rows)
resolved=[r for r in rows if r['resolved']=='True']; assert len(resolved)==11230
old=[r for r in resolved if r['original_accepted']=='True']; new=[r for r in resolved if r['reconstructed_grid']!='']
assert (len(old),sum(r['original_wrong']=='True' for r in old))==(11223,23)
assert (len(new),sum(r['reconstructed_wrong']=='True' for r in new))==(11222,22)
for r in resolved:
    if r['original_accepted']=='True':
        assert (r['original_pred']=='True')==(float(r['original_P'])*float(r['original_D'])<0)
        assert (r['original_wrong']=='True')==((float(r['original_P'])*float(r['original_D'])<0)!=(float(r['reference_P'])*float(r['reference_D'])<0))
    if r['reconstructed_grid']!='':
        assert (r['reconstructed_wrong']=='True')==(float(r['reconstructed_P'])*float(r['reference_P'])<=0)
diff=[r for r in resolved if ((r['reconstructed_grid']!='')!=(r['original_accepted']=='True')) or (r['reconstructed_grid']!='' and r['original_accepted']=='True' and r['reconstructed_wrong']!=r['original_wrong'])]
assert len(diff)==1;r=diff[0];assert (r['model'],r['image_index'],r['calibration'])==('beitv2_base_patch16_224.in1k_ft_in1k','479','raw')
b=(H/'e3_gap_original.json').read_bytes();assert hashlib.sha256(b).hexdigest()==r['source_sha256']=='ef3ee77b2a0bc00dab5691b1dfbf5917675597d8974c076a898d49445da0eaa3'
z=json.loads(b);q=next(x for x in z['results'] if x['method']=='Adaptive-B');assert q['n']==[64,64] and q['accepted'] and q['pred'] and z['truth'] is False
assert q['P']==float(r['original_P']) and q['D']==float(r['original_D'])
ns=[{x['t']:x for x in v['nodes']} for v in z['reference']];assert [v['n'] for v in z['reference']]==[8192,16]
assert sum(j/64 not in ns[1] for j in range(64))==48
print('PASS: 11,264 archived records; 11,223 accepted / 23 wrong; exactly one incomplete-node discrepancy. No GPU node values imputed.')
