#!/usr/bin/env python3
"""Run stored-record verification and, optionally, regenerate numerical outputs.
All output is written to a newly created directory outside the preserved inputs.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
P = ROOT / 'analysis/presentation'
F = P / 'followup'


def main():
    if '--mode' in sys.argv and sys.argv[sys.argv.index('--mode')+1] == 'final':
        args = sys.argv[1:]; i = args.index('--mode'); del args[i:i+2]
        subprocess.run([sys.executable, '-B', str(ROOT/'analysis/final_v518/replay_final.py'), *args], check=True)
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mode', choices=['verify', 'locked', 'analysis', 'all', 'final'], default='verify')
    args = ap.parse_args()
    if sys.flags.optimize:
        ap.error('Do not use Python -O')
    out = args.out.resolve()
    if out == ROOT or ROOT in out.parents:
        ap.error('Choose an output directory outside the repository')
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    env.pop('PYTHONOPTIMIZE', None)
    report = {'mode': args.mode, 'checks': [], 'status': 'RUNNING',
              'new_gpu_execution': False}
    def write_report():
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    def run(name, script, *arguments):
        logfile = out / (name + '.log')
        print('START', name, flush=True)
        with logfile.open('w') as f:
            result = subprocess.run([sys.executable, '-B', str(script), *map(str,arguments)],
                                    cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        status = 'PASS' if result.returncode == 0 else 'FAIL'
        report['checks'].append(dict(name=name, status=status, returncode=result.returncode,
                                    log=logfile.name))
        write_report()
        print(status, name, flush=True)
        if result.returncode:
            raise RuntimeError(f'{name}: see {logfile}')
    try:
        for name, path in [
            ('inputs', 'verify_inputs.py'),
            ('gpu_e23', 'gpu_replay_e23/verify.py'),
            ('gpu_e4', 'gpu_replay_e4/verify.py'),
            ('gpu_e56', 'gpu_replay/verify.py'),
            ('relocated_e5', 'portable/evidence/e5/verify.py'),
            ('relocated_e46', 'portable/evidence/e46/verify.py'),
            ('adaptive_original', 'analysis/presentation/followup/adaptive_original/verify.py')]:
            run(name, ROOT/path)
        if args.mode in ('locked', 'all'):
            run('original_locked', ROOT/'analysis/source_replay/replay_locked.py', '--out', out/'locked')
        if args.mode in ('analysis', 'all'):
            run('cpu_replay', ROOT/'analysis/replay.py', '--out', out/'cpu')
        if args.mode == 'all':
            dest = out/'presentation'
            dest.mkdir()
            for script in ('generate', 'extended', 'calibration', 'finish_statistics', 'selector_statistics'):
                run(script, P/(script+'.py'), '--out', dest)
            run('recovered_ablation', P/'recover_ablation.py', '--out', dest/'recovered_ablation')
            run('factorial', F/'heldout_factorial.py', '--data', F/'factorial_E.csv.gz', '--out', dest/'factorial_results.csv')
            run('nonrotary', F/'additional/replay_nonrotary.py', '--data', F/'additional/nonrotary_E_damage.npz', '--out', dest/'nonrotary_results.csv')
            run('adaptive_gap', F/'adaptive_gap.py', '--root', ROOT, '--out', dest/'adaptive_gap.csv')
            work = dest/'rotary_development'
            work.mkdir()
            for filename in ('rotary_E.npz', 'development_endpoints.csv', 'norms.csv'):
                shutil.copyfile(F/'completion'/filename, work/filename)
            run('rotary_development', F/'completion/replay.py', '--data', work)
        report['status']='PASS'
    except BaseException:
        report['status']='FAIL'
        raise
    finally:
        write_report()
    print('REPORT', out/'report.json', flush=True)

if __name__ == '__main__':
    main()
