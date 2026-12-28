"""Check stored relocated E5 pilot against the pinned original result."""
import hashlib, json, math
from pathlib import Path
HERE=Path(__file__).resolve().parent
PIN='205c03c646eb39e305f4f7e253c25589657cc132b23095c31009b068a2bd6ccd'
RUNTIME='3c4ccbb31cd78b25a9710553ef70527065b72712a57989012440c591cbbb1c3a'
def verify(pilot, reference):
    b=reference.read_bytes();assert hashlib.sha256(b).hexdigest()==PIN
    old=json.loads(b); new=json.loads(pilot.read_bytes())
    assert new['model']==old['model']=='deit_P1' and old['index']==0
    assert new['reference_sha256']==PIN and new['runtime_sha256']==RUNTIME
    assert new['timm']=='0.3.2' and new['torch']=='2.8.0a0+5228986c39.nv25.06' and new['gpu']=='NVIDIA H200'
    assert [c['mode'] for c in new['cases']]==['raw','centered']
    n=exact=decisions=audits=0;mx=0.
    def cmp(a,b):
        nonlocal n,exact,mx
        assert math.isfinite(a) and math.isfinite(b)
        n+=1;exact+=int(a==b);mx=max(mx,abs(a-b));assert abs(a-b)<=1e-9+1e-6*abs(b)
    for c in new['cases']:
        ref=old['modes'][c['mode']];assert len(c['rays'])==len(ref['rays'])==2
        for a,b in zip(c['rays'],ref['rays']):
            assert len(a['nodes'])==len(b['nodes'])==4
            for x,y in zip(a['nodes'],b['nodes']):
                assert x['t']==y['t']
                for k in ('CE','L','G'):cmp(x[k],y[k])
            cmp(a['endpoint'],b['endpoint'])
        for k in ('D','P0','mid','m2','three','correction'):cmp(c['score'][k],ref[k])
        for k in ('accepted','truth_tie','local_error','mid_error','m2_error','three_error'):
            assert c['score'][k]==ref[k];decisions+=1
        assert c['audit']==(ref['numerical_ok'] if ref['audit_performed'] else None)
        audits+=int(ref['audit_performed'])
    assert n==new['numeric_values']==64 and exact==new['exact_values']==64 and mx==new['max_abs_error']==0
    assert new['status']=='PASS' and not new['mismatches']
    return dict(status='PASS',scalar_comparisons=n,exact_scalar_matches=exact,max_abs_error=mx,classification_decisions=decisions,audit_outcomes=audits,reference_sha256=PIN,runtime_sha256=RUNTIME,model='deit_P1',index=0,scope='Stored evidence from one relocated E5 pilot on original system; not a fresh GPU execution of the packaged adapter.')
if __name__=='__main__':
    if __import__('sys').flags.optimize:raise SystemExit('Do not use Python -O')
    print(json.dumps(verify(HERE/'comparison.json',HERE/'reference.json'),indent=2))
