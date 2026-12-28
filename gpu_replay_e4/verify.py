"""Independently compare stored E4 replay and historical stage files."""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = ('01_early.json','02_B.json','03_reference.json','result.json')
SKIP = {'seconds','peak_bytes','incremental_peak_bytes','previous','receipts'}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def compare(a,b,path,s):
    assert type(a) is type(b), path
    if isinstance(a,dict):
        assert set(a)-SKIP == set(b)-SKIP, path
        for k in sorted(set(a)-SKIP):
            compare(a[k],b[k],path+'/'+k,s)
    elif isinstance(a,list):
        assert len(a)==len(b), path
        for i,(x,y) in enumerate(zip(a,b)):
            compare(x,y,path+'/'+str(i),s)
    elif type(a) is float:
        assert math.isfinite(a) and math.isfinite(b), path
        s['scalar_comparisons'] += 1
        s['exact_scalar_matches'] += int(a==b)
        assert a==b,(path,a,b)
    else:
        assert a==b,(path,a,b)

def receipts(d):
    result=read(d/'result.json')
    assert set(result['receipts'])==set(NAMES)-{'result.json'}
    for n,h in result['receipts'].items():
        assert sha(d/n)==h,(d,n)
    return result

def main():
    assert __debug__, 'Do not run with -O'
    index=read(ROOT/'reference_index.json')
    assert len(index)==556
    reports=sorted((ROOT/'reports').glob('*.json'))
    assert len(reports)==17
    total=collections.Counter();seen=set();reviews=[];models=set()
    expected_extra={('beit_base_patch16_224.in22k_ft_in22k_in1k','0166_centered'),('beitv2_base_patch16_224.in1k_ft_in1k','0049_raw'),('vit_betwixt_patch16_reg4_gap_256.sbb_in1k','0109_raw')}
    for p in reports:
        r=read(p);model=r['model'];assert model not in models;models.add(model)
        assert r['status']=='PASS' and not r['mismatches']
        assert len(r['cases'])==r['expected_cases']==r['completed_cases']
        local=collections.Counter();keys=set()
        for c in r['cases']:
            key=f"{c['index']:04d}_{c['metric']}";rel=model+'/'+key
            assert (model,key) not in seen;seen.add((model,key));keys.add(key)
            old=ROOT/'references'/rel;new=ROOT/'cases'/rel
            assert sha(old/'result.json')==c['reference_sha256']
            assert sha(new/'result.json')==c['replay_sha256']
            a,b=receipts(old),receipts(new)
            assert a['status']==b['status']==c['historical_status']==c['replay_status']
            assert c['comparison_pass']
            if a['status']=='REVIEW':reviews.append((model,key))
            for n in NAMES:
                assert sha(old/n)==index[rel+'/'+n]['sha256']
                compare(read(new/n),read(old/n),rel+'/'+n,local)
        assert keys=={f'{i:04d}_{m}' for i in (0,64,511,1023) for m in ('raw','centered')}|{k for m,k in expected_extra if m==model}
        assert local['scalar_comparisons']==r['numeric_values'] and local['exact_scalar_matches']==r['exact_values']
        total.update(local)
    assert len(seen)==139
    assert set(index)=={m+'/'+k+'/'+n for m,k in seen for n in NAMES}
    assert set(x.relative_to(ROOT/'cases').as_posix() for x in (ROOT/'cases').rglob('*.json'))==set(index)
    assert set(x.relative_to(ROOT/'references').as_posix() for x in (ROOT/'references').rglob('*.json'))==set(index)
    assert len(reviews)==5
    expected=read(ROOT/'verification.json')
    assert sorted(reviews)==sorted((x['model'],x['case']) for x in expected['review_cases'])
    assert sha(ROOT/'original_layout_runner.py')==expected['runner_sha256']
    pilot=ROOT/'pilot'/'vit_small_patch16_224.augreg_in1k'/'0000_raw';ref=ROOT/'references'/'vit_small_patch16_224.augreg_in1k'/'0000_raw'
    receipts(pilot);ps=collections.Counter()
    for n in NAMES:compare(read(pilot/n),read(ref/n),'pilot/'+n,ps)
    assert ps['scalar_comparisons']==ps['exact_scalar_matches']==153
    assert total['scalar_comparisons']==total['exact_scalar_matches']==21127
    print(json.dumps(dict(status='PASS',jobs=len(reports),paired_cases=len(seen),historical_reference_files=len(index),**total,historical_review=len(reviews),reproduced_review=len(reviews),pilot_scalar_matches=153),indent=2))

if __name__=='__main__':main()
