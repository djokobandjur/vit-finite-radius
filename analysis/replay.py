#!/usr/bin/env python3
"""Integrated CPU replay of preserved results; never modifies input files."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def load(p):
    return json.loads(p.read_text())

def compare(a, b, label=''):
    if isinstance(b, dict):
        assert isinstance(a, dict) and set(a) == set(b), label
        for k in b:
            compare(a[k], b[k], label + '/' + k)
    elif isinstance(b, list):
        assert isinstance(a, list) and len(a) == len(b), label
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, label + '/' + str(i))
    elif isinstance(b, float):
        assert isinstance(a, (float, int)) and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12), (label,a,b)
    else:
        assert a == b, (label,a,b)

def verify():
    n = 0
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h, name = line.split('  ',1)
        with (ROOT/name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == h, name
        n += 1
    return n

def counts(d, pred, resolved=False):
    use = d[pred].notna()
    if resolved:
        use &= d.resolved
    return {'n':int(use.sum()), 'wrong':int(((d[pred]*d.d<=0)&use).sum())}

def compare_counts(d, ref, keys):
    assert len(d) == ref['comparisons']
    for k in keys:
        compare(counts(d,k,k=='P'),ref['errors'][k],k)
    keep = abs(4*(d.m2-d.m1)/3)<abs(d.m1)
    compare({'kept':int(keep.sum()),'wrong':int((keep&(d.m1*d.d<=0)).sum())},ref['check'],'check')

def run(script,args,log):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    with log.open('w') as f:
        subprocess.run([sys.executable,'-B',str(script),*map(str,args)],cwd=script.parent,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--archives',type=Path)
    a=ap.parse_args(); out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    assert not sys.flags.optimize
    report={'verified_files':verify(),'panels':{}}
    s1=ROOT/'e2_e3_e6';s3=ROOT/'e4';s4=ROOT/'e5';s2=ROOT/'mechanism_benchmark'
    ref=load(s1/'results/ordering_summary.json')
    for p in ('E2_6','E2_11','E3_11'):
        d=pd.read_csv(s1/'data/positional'/f'{p}.csv')
        assert not d.duplicated(['model','image_index','calibration']).any()
        assert int(d.resolved.sum())==ref[p]['resolved']
        compare_counts(d,ref[p],ref[p]['errors'])
        report['panels'][p]=len(d)
    w=pd.concat([pd.read_csv(s1/'data/weights'/f'E6_{x}.csv.gz') for x in ('base','followup')],ignore_index=True)
    assert not w.duplicated(['factor','model','group','image_id','calibration']).any()
    keys=['model','group','image_id','calibration','image_path']
    subsets=[w[w.factor==f].sort_values(keys)[keys].reset_index(drop=True) for f in (.25,.5,1.)]
    assert subsets[0].equals(subsets[1]) and subsets[0].equals(subsets[2])
    for (group,factor),d in w.groupby(['group','factor']):
        p=f'E6_{group}_{factor:g}'; compare_counts(d,ref[p],ref[p]['errors']);report['panels'][p]=len(d)
    for f,suffix in [('0.25','025'),('1','1')]:
        dest=out/f'E6_{suffix}.json'
        run(s1/'analysis/e5b_analysis.py',['test',s1/f'data/weights/cases_{f}.csv.gz',s1/f'data/weights/rays_{f}.csv',dest],out/f'E6_{suffix}.log')
        compare(load(dest),load(s1/f'results/E6_frozen_{suffix}.json'),f'E6_{suffix}')
    for p in ('E4_6','E4_11'):
        d=pd.read_csv(s3/f'data/{p}.csv.gz');r=load(s3/f'data/{p}_summary.json')['summary']
        assert not d.duplicated(['model','image_index','calibration']).any()
        assert len(d)==r['n'] and int(d.resolved.sum())==r['resolved']
        for k in ('P0','PH','P','L0','m1','m2','d_half','quadratic_half'):
            compare(counts(d,k,k=='P'),r[k],p+'/'+k)
        keep=d.check
        assert int(keep.sum())==r['check']['kept'] and int((keep&(d.m1*d.d<=0)).sum())==r['check']['wrong']
        dest=out/f'{p}_bootstrap.json'
        run(s3/'analysis/e4_bootstrap.py',[s3/f'data/{p}.csv.gz',dest],out/f'{p}.log')
        compare(load(dest),load(s3/f'results/{p}_bootstrap.json'),p)
        report['panels'][p]=len(d)
    src=s4/'DECOUPLING_E5A_Production_v1.0'
    run(src/'test_cpu.py',['--local'],out/'E5_test.log')
    run(src/'analyze.py',['--out',out/'E5'],out/'E5.log')
    compare(load(out/'E5/summary.json'),load(s4/'results/summary.json'),'E5')
    run(src/'replay_supplementary.py',['--out',out/'E5/supplementary_replay.json'],out/'E5_supplementary.log')
    compare(load(out/'E5/supplementary_replay.json'),load(s4/'results/supplementary_replay.json'),'E5 supplementary')
    report['panels']['E5']=load(out/'E5/summary.json')['pooled']['total']
    ref2=load(s2/'results/replay_summary.json')
    paths=pd.read_csv(s2/'data/mechanism_paths.csv');pairs=pd.read_csv(s2/'data/benchmark_pairs.csv')
    assert len(paths)==ref2['mechanism']['paths'] and int(paths.strict.sum())==ref2['mechanism']['strict']
    grouped=pairs.groupby(['cohort','model','image','calibration']);assert (grouped.size()==4).all()
    speedup=np.exp((np.log(pairs.seconds_A/pairs.seconds_B)).groupby([pairs.cohort,pairs.model,pairs.image,pairs.calibration]).mean())
    assert len(speedup)==1088 and len(pairs)==4352 and (pairs.seconds_A>pairs.seconds_B).all()
    compare(float(speedup.median()),ref2['benchmark']['all']['median_speedup'],'benchmark median')
    report['mechanism_paths']=len(paths);report['strict_paths']=int(paths.strict.sum());report['benchmark_pairs']=len(pairs);report['benchmark_median_speedup']=float(speedup.median())
    report['raw_mechanism_benchmark_replay']=False
    if a.archives:
        run(s2/'analysis/replay_mechanism_benchmark.py',[a.archives.resolve(),out/'mechanism_benchmark'],out/'mechanism_benchmark.log')
        compare(load(out/'mechanism_benchmark/results/replay_summary.json'),ref2,'mechanism benchmark')
        report['raw_mechanism_benchmark_replay']=True
    report['total_comparisons']=sum(report['panels'].values());assert report['total_comparisons']==247808
    report['status']='PASS'; (out/'integrated_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
