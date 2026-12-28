#!/usr/bin/env python3
"""Run the original frozen statistical analyses without modifying their inputs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify():
    count = 0
    for line in (ROOT / 'SOURCE_SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        with (ROOT / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError(f'Source identity mismatch: {name}')
        count += 1
    return count


def compare(a, b, path='', allow_float=False):
    differences = []
    if isinstance(b, dict):
        if not isinstance(a, dict) or a.keys() != b.keys():
            raise ValueError(f'Keys differ: {path}')
        for k in b:
            differences += compare(a[k], b[k], path + '/' + k, allow_float)
    elif isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            raise ValueError(f'List differs: {path}')
        for i, (x, y) in enumerate(zip(a, b)):
            differences += compare(x, y, path + '/' + str(i), allow_float)
    elif type(a) != type(b) or a != b:
        if not (allow_float and type(a) is float and type(b) is float
                and math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-13)):
            raise ValueError(f'Value differs: {path}: {a!r} != {b!r}')
        differences.append({'field': path, 'replayed': a, 'reference': b,
                            'absolute_difference': abs(a-b)})
    return differences


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    if sys.flags.optimize:
        ap.error('Do not use Python -O')
    out = args.out.resolve()
    repo = ROOT.parents[1]
    if out == repo or repo in out.parents:
        ap.error('Use an output directory outside the repository')
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONOPTIMIZE', None)
    tests = [
        ('E3', 'E3/e3_frozen_analysis.py', ['data/E3_slopes.csv.gz', 'E4/candidate.json'], 'E3/e3_frozen_result.json'),
        ('E4', 'E4_known11/e4_known11_frozen_analysis.py', ['data/E4_known11.csv.gz'], 'E4_known11/e4_known11_frozen_result.json'),
        ('E5', 'E5/e5a_supplementary_analysis.py', ['data/E5_later18.csv.gz'], 'E5/e5a_supplementary_result.json'),
        ('E6', 'E6/e5b_analysis.py', ['test', 'data/E6_weights_cases.csv.gz', 'data/E6_weights_rays.csv'], 'E6/e5b_result.json'),
        ('E6_full', 'E6/e5b_analysis.py', ['test', 'data/E6_weights_full_cases.csv.gz', 'data/E6_weights_full_rays.csv'], 'E6/e5b_full_result.json'),
        ('E6_comparison', 'E6/e5b_full_targets.py', ['data/E6_weights_cases.csv.gz', 'data/E6_weights_rays.csv', 'data/E6_weights_full_cases.csv.gz', 'data/E6_weights_full_rays.csv'], 'E6/e5b_full_comparison.json')]
    report = {'status': 'RUNNING', 'source_files': verify(), 'tests': [], 'new_gpu_execution': False}
    def save():
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    try:
        for name, script, argv, reference in tests:
            dest = out/(name+'.json')
            with (out/(name+'.log')).open('w', encoding='utf-8') as f:
                subprocess.run([sys.executable, '-B', str(ROOT/'locked_test'/script), *argv, str(dest)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            a, b = dest.read_bytes(), (ROOT/'locked_test'/reference).read_bytes()
            diff = compare(json.loads(a), json.loads(b), allow_float=(name=='E6_comparison'))
            report['tests'].append({'test':name,'status':'PASS','byte_identical':a==b,'float_differences':diff,'replayed_sha256':hashlib.sha256(a).hexdigest(),'reference_sha256':hashlib.sha256(b).hexdigest()})
            save()
            print('PASS',name,'byte_identical',a==b,'float_differences',len(diff),flush=True)
        report['status'] = 'PASS'
    except BaseException:
        report['status'] = 'FAIL'
        raise
    finally:
        save()

if __name__ == '__main__':
    main()
