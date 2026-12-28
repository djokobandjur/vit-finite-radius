"""Compare selected stored E2/E3 GPU measurements against pinned historical JSONs."""
import ast
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ('CE', 'grad', 'G', 'R_HVP', 'H')
NODES = (0., .25, .5, .75, 1.)
KEYS = {(i,m) for i in (0,511) for m in ('raw','centered')}
ATOL, RTOL = 1e-9, 1e-6

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def compare(a,b,stats):
    for k in FIELDS:
        x,y=float(a[k]),float(b[k]); assert math.isfinite(x) and math.isfinite(y)
        d=abs(x-y); ratio=d/(ATOL+RTOL*abs(y))
        assert ratio<=1,(k,x,y,d,ratio)
        stats['scalar_comparisons']+=1
        stats['exact_scalar_matches']+=int(x==y)
        stats['max_abs_error']=max(stats['max_abs_error'],d)
        stats['max_error_over_tolerance']=max(stats['max_error_over_tolerance'],ratio)
        if d: stats['nonexact_by_field'][k]+=1

def counter():
    return dict(scalar_comparisons=0,exact_scalar_matches=0,max_abs_error=0.,max_error_over_tolerance=0.,nonexact_by_field=collections.Counter())

def main():
    assert __debug__, 'Do not run with -O'
    index=read(ROOT/'reference_index.json'); assert len(index)==112
    identity=read(ROOT/'source_identity.json')
    runner=ROOT/'original_layout_runner.py';assert sha(runner)==identity['runner_sha256']
    table=next(ast.literal_eval(n.value) for n in ast.parse(runner.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TABLE' for t in n.targets))
    jobs={m:(k,h) for k,m,h in (line.split() for line in table.strip().splitlines())}; assert len(jobs)==17
    assert set(jobs)=={p.stem for p in (ROOT/'reports').glob('*.json')}
    seen=set();tot=counter();panelstats={k:counter() for k in ('E2-11','E3-11','E2-6')};diffmodels={};historical=collections.Counter()
    for model,(family,expected) in sorted(jobs.items()):
        r=read(ROOT/'reports'/f'{model}.json'); assert r['model']==model and r['family']==family
        assert r['status']=='PASS' and not r['mismatches']; assert r['gpu']=='NVIDIA H200'
        panels=('E2-11','E3-11') if family=='N' else ('E2-6',)
        assert r['expected_cases']==r['completed_cases']==len(r['cases'])==4*len(panels)
        expected_keys={(panel,i,m) for panel in panels for i,m in KEYS}
        assert {(c['panel'],c['index'],c['metric']) for c in r['cases']}==expected_keys
        local=counter(); pins=[]; hashes={}
        for c in r['cases']:
            panel,i,m=c['panel'],c['index'],c['metric']; key=f'{panel}/{model}/{i:04d}_{m}.json'
            assert key not in seen;seen.add(key)
            p=ROOT/'references'/key; h=sha(p); assert h==index[key]['sha256']==c['reference_sha256']
            hashes[panel,i,m]=h
            old=read(p); assert old['metric']==m and old['status']==c['historical_status'];historical[old['status']]+=1
            pins.append(old['pins'])
            if family=='B':assert r['source_identity']==old['pins']
            assert len(old['reference'])==2 and len(c['measurements'])==10
            nodes={ray:{n['t']:n for n in old['reference'][j]['nodes']} for j,ray in enumerate(('S1','Full'))}
            assert {(z['ray'],z['t']) for z in c['measurements']}=={(ray,t) for ray in ('S1','Full') for t in NODES}
            for z in c['measurements']:
                for stat in (local,tot,panelstats[panel]):compare(z['values'],nodes[z['ray']][z['t']],stat)
        assert all(p==pins[0] for p in pins)
        ph=[digest(''.join(hashes[panel,i,m] for i in (0,511) for m in ('raw','centered'))) for panel in panels]
        assert (digest(''.join(ph)) if family=='N' else ph[0])==expected
        assert local['scalar_comparisons']==r['numeric_values'] and local['exact_scalar_matches']==r['exact_values']
        assert local['max_abs_error']==r['max_abs_error'] and local['max_error_over_tolerance']==r['max_error_over_tolerance']
        if local['scalar_comparisons']!=local['exact_scalar_matches']:diffmodels[model]=local
    assert seen==set(index)=={p.relative_to(ROOT/'references').as_posix() for p in (ROOT/'references').rglob('*.json')}
    p=read(ROOT/'pilot.json'); assert p['status']=='PASS' and not p['mismatches']
    assert p['model']=='vit_betwixt_patch16_reg4_gap_256.sbb_in1k'
    assert {(z['panel'],z['ray'],z['t']) for z in p['measurements']}=={(panel,ray,t) for panel in ('E2','E3') for ray in ('S1','Full') for t in NODES}
    pilot=counter()
    for z in p['measurements']:
        old=read(ROOT/'references'/f"{z['panel']}-11"/p['model']/'0000_raw.json')
        nodes={n['t']:n for n in old['reference'][('S1','Full').index(z['ray'])]['nodes']}
        compare(z['values'],nodes[z['t']],pilot)
    assert pilot['scalar_comparisons']==pilot['exact_scalar_matches']==p['numeric_values']==p['exact_values']==100
    assert tot['scalar_comparisons']==5600 and tot['exact_scalar_matches']==5520
    assert tot['max_abs_error']==2.444232038989469e-10
    result=dict(status='PASS',jobs=len(jobs),paired_cases=len(seen),historical_reference_files=len(index),**tot,panels=panelstats,nonexact_by_model=diffmodels,historical_status_counts=historical,pilot=pilot,full_gpu_reproduction=False,portable_gpu_execution_tested=False,**identity)
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=='__main__':main()
