"""Independently compare stored GPU replay measurements with pinned historical records."""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ATOL, RTOL = 1e-9, 1e-6
E5_MODELS = {'deit_P'+str(i) for i in range(1,7)} | {'swin_P'+str(i) for i in range(1,7)} | {'deit_large_patch16_LS','rope_axial_deit_large','rope_axial_ape_deit_large','rope_mixed_deit_large','rope_mixed_ape_deit_base','swin_rope_mixed_base'}
E6_MODELS = {'augreg_vit_small','deit_base','swin_tiny','swinv2_tiny','beit_base','beitv2_base','relpos_small','medium_reg1','moco_v3_base','dinov2_small_reg4','rope_mixed_deit_base','own_deit_P1'}
E6_NODES = ('0','125','25','50','75','875')
E6_FIELDS = {kind+t for kind in ('CE','L','G') for t in E6_NODES} | {'CE1'}

def check():
    if not __debug__: raise RuntimeError('Do not run with -O')
    jobs=set(); refs=set(); results={}; failures=[]
    for p in sorted((ROOT/'reports').glob('*.json')):
        r=json.loads(p.read_text()); panel,model,group=(r[k] for k in ('panel','model','group'))
        job=(panel,model,group); assert job not in jobs and p.stem=='__'.join(job); jobs.add(job)
        assert r['status']=='PASS' and not r['mismatches'] and r['gpu']=='NVIDIA H200'
        expected={(i,m) for i in (0,64,511,1023) for m in ('raw','centered')} if panel=='E5' else {(f,i,c) for f in (.25,.5,1.) for i in ((0,50,511,1023,400,500) if (model,group,f)==('beitv2_base','mlp',1.) else (0,50,511,1023)) for c in ('layer','output')}
        seen=set(); vals=0; actual_audits=0; legacy_audits=0; bad=0; maxabs=0.; maxratio=0.; exact=0
        def compare(a,b):
            nonlocal vals,maxabs,maxratio,exact
            a,b=float(a),float(b); assert math.isfinite(a) and math.isfinite(b)
            d=abs(a-b); ratio=d/(ATOL+RTOL*abs(b)); assert ratio<=1,(job,a,b,ratio)
            vals+=1; exact+=a==b; maxabs=max(maxabs,d); maxratio=max(maxratio,ratio)
        for c in r['cases']:
            h=c['reference_sha256']; assert len(h)==64
            b=(ROOT/'references'/f'{h}.json').read_bytes(); assert hashlib.sha256(b).hexdigest()==h; refs.add(h); old=json.loads(b)
            if panel=='E5':
                key=(c['index'],c['mode']); assert old['model']==model and old['index']==c['index']
                ref=old['modes'][c['mode']]; assert len(c['rays'])==len(ref['rays'])==2
                for a,z in zip(c['rays'],ref['rays']):
                    assert [n['t'] for n in a['nodes']]==[n['t'] for n in z['nodes']]==[0.,.25,.5,.75]
                    for n,o in zip(a['nodes'],z['nodes']):
                        for k in ('CE','L','G'):compare(n[k],o[k])
                    compare(a['endpoint'],z['endpoint'])
                for k in ('D','P0','mid','m2','three','correction'):compare(c['score'][k],ref[k])
                for k in ('accepted','truth_tie','local_error','mid_error','m2_error','three_error'):assert c['score'][k]==ref[k],(job,key,k)
                if ref['audit_performed']:
                    assert c['audit'] is ref['numerical_ok']; actual_audits+=1; bad+=c['audit'] is False
                else:assert c['audit'] is None
                legacy_audits+=ref['numerical_ok'] not in (None,'')
            else:
                key=(c['factor'],c['index'],c['calibration']); ident=old['identity']; assert ident.get('parent',ident)['model']==model and ident.get('parent',ident)['group']==group and ident['factor']==c['factor']
                assert len(c['rows'])==len(old['rows'])==2 and {a['ray'] for a in c['rows']}=={'S1','Full'}
                for a,z in zip(c['rows'],old['rows']):
                    assert {k for k in a if k.startswith(('CE','L','G'))}==E6_FIELDS
                    for k in ('model','group','calibration','image_id','ray'):assert a[k]==z[k]
                    assert a['calibration']==c['calibration']
                    for k in sorted(E6_FIELDS):compare(a[k],z[k])
                    assert a['audit']==z['audit']
                    if a['audit'] not in (None,''):
                        actual_audits+=1;legacy_audits+=1;bad+=a['audit']=='FAIL'
                        if a['audit']=='FAIL':failures.append(dict(model=model,group=group,factor=c['factor'],index=c['index'],calibration=c['calibration'],ray=a['ray'],image_id=a['image_id']))
            assert key not in seen;seen.add(key)
        assert seen==expected,(job,seen^expected)
        assert (vals,legacy_audits,bad,maxabs,maxratio)==(r['n_values'],r['n_audit'],r['historical_audit_failures'],r['max_abs_error'],r['max_error_over_tolerance']),(job,vals,legacy_audits,bad,maxabs,maxratio,r['n_audit'])
        d=results.setdefault(panel,dict(jobs=0,paired_cases=0,scalar_comparisons=0,exact_scalar_matches=0,audit_outcomes_compared=0,historical_audit_failures=0,max_abs_error=0.,max_error_over_tolerance=0.))
        for k,v in [('jobs',1),('paired_cases',len(seen)),('scalar_comparisons',vals),('exact_scalar_matches',exact),('audit_outcomes_compared',actual_audits),('historical_audit_failures',bad)]:d[k]+=v
        d['max_abs_error']=max(d['max_abs_error'],maxabs);d['max_error_over_tolerance']=max(d['max_error_over_tolerance'],maxratio)
    assert jobs==({('E5',m,'position') for m in E5_MODELS}|{('E6',m,g) for m in E6_MODELS for g in ('qkv','mlp')})
    assert refs=={p.stem for p in (ROOT/'references').glob('*.json')}==set(json.loads((ROOT/'reference_index.json').read_text()))
    assert {(f['model'],f['group'],f['factor'],f['index'],f['calibration'],f['ray']) for f in failures}=={('beitv2_base','mlp',1.,400,'output','S1'),('beitv2_base','mlp',1.,500,'layer','S1')}
    return {'status':'PASS','historical_reference_files':len(refs),'panels':results,'reproduced_audit_failures':sorted(failures,key=lambda f:f['index']),'absolute_tolerance':ATOL,'relative_tolerance':RTOL}

if __name__=='__main__':print(json.dumps(check(),indent=2,sort_keys=True))
