"""Independently compare stored relocated E4/E6 pilot records against pinned original records."""
import hashlib, json, math
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MODEL='vit_small_patch16_224.augreg_in1k'
SKIP={'seconds','peak_bytes','incremental_peak_bytes','previous','receipts'}
FILES=('01_early.json','02_B.json','03_reference.json','result.json')
E6_PINS={'layer':'a2216ee49f8558bee3f9b555e9e954ac93c1357d3968194cf244a8fb5ab2a874','output':'30ba12825184d8eef36b748e6818874d1553961ac86dd680367a2ebfaa32b864'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def check():
    if not __debug__:raise RuntimeError('Do not use -O')
    out={}
    for panel,expected,version in [('E4',153,'1.0.19'),('E6',76,'1.0.22')]:
        n=exact=0; maxerr=0.
        def compare(a,b,path):
            nonlocal n,exact,maxerr
            assert type(a) is type(b),path
            if isinstance(a,dict):
                assert set(a)-SKIP==set(b)-SKIP,path
                for k in sorted(set(a)-SKIP):compare(a[k],b[k],path+'/'+k)
            elif isinstance(a,list):
                assert len(a)==len(b),path
                for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
            elif isinstance(a,float):
                assert math.isfinite(a) and math.isfinite(b),path
                d=abs(a-b);assert d<=1e-9+1e-6*abs(b),path
                n+=1;exact+=a==b;maxerr=max(maxerr,d)
            else:assert a==b,path
        if panel=='E4':
            ref=HERE/'E4_reference'; new=HERE/'E4_replay'/MODEL/'0000_raw'
            original=ROOT/'gpu_replay_e4/references'/MODEL/'0000_raw'
            assert sha(ref/'result.json')=='710c012b18aec803ef5ece14c265f034add7462448fc9b796a4299e5fc066d4e'
            for folder in (ref,new):
                result=read(folder/'result.json');assert result['status']=='PASS'
                assert set(result['receipts'])==set(FILES)-{'result.json'}
                for name,h in result['receipts'].items():assert sha(folder/name)==h
            for name in FILES:
                assert sha(ref/name)==sha(original/name),name
                compare(read(new/name),read(original/name),name)
        else:
            for cal,h in E6_PINS.items():
                ref=HERE/'E6_reference'/f'{cal}.json'; original=ROOT/'gpu_replay/references'/f'{h}.json'
                assert sha(ref)==sha(original)==h
                old=read(original);new=read(HERE/f'E6_replay_{cal}.json')
                assert len(new)==len(old['rows'])==2
                assert {r['ray'] for r in new}=={'S1','Full'}
                compare(new,old['rows'],cal)
        report=read(HERE/f'{panel}_comparison.json')
        assert report['status']=='PASS' and not report['mismatches']
        assert report['gpu']=='NVIDIA H200' and report['timm']==version
        assert report['torch']=='2.8.0a0+5228986c39.nv25.06'
        assert (n,exact,maxerr)==(expected,expected,0.)
        assert (n,exact,maxerr)==(report['numeric_values'],report['exact_values'],report['max_abs_error'])
        out[panel]={'status':'PASS','scalar_comparisons':n,'exact_scalar_matches':exact,'max_abs_error':maxerr,'timm':version}
    summary=read(HERE/'summary.json'); assert summary=={'status':'PASS','numeric_values':229,'exact_values':229,'max_abs_error':0.}
    return {'status':'PASS','panels':out,'scalar_comparisons':229,'exact_scalar_matches':229,'max_abs_error':0.,'original_reference_files':6,'scope':'Stored relocated pilot evidence on the original H200 system; not a fresh GPU run or a test of all repository launchers.'}
if __name__=='__main__':print(json.dumps(check(),indent=2,sort_keys=True))
