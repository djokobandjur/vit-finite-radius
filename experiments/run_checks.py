"""Run bounded local tests. GPU methods are not invoked."""
import sys,subprocess,json,os,ast,hashlib,argparse
from pathlib import Path
H=Path(__file__).resolve().parent; E=H/'experiments'; results=[]
ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path);ap.add_argument('--only',default='',help='Run labels containing this string');args=ap.parse_args()
def checkpoint():
    report={'tests':results,'passed':sum(r['exit']==0 for r in results),'total':len(results),'all_pass':bool(results) and all(r['exit']==0 for r in results),'gpu_replay':False}
    if args.report:args.report.write_text(json.dumps(report,indent=2)+'\n')
    return report
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
for p in H.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
for r in json.loads((H/'source_registry.json').read_text()):assert hashlib.sha256((H/r['file']).read_bytes()).hexdigest()==r['included_sha256'],r['file']
def run(label,cwd,command,limit=90):
    if args.only and args.only.lower() not in label.lower():return
    try:
        p=subprocess.run([sys.executable,*command],cwd=cwd,env=env,text=True,capture_output=True,timeout=limit)
        rec={'label':label,'exit':p.returncode,'output':p.stdout.strip(),'stderr':p.stderr.strip()}
    except subprocess.TimeoutExpired as e:
        rec={'label':label,'exit':None,'output':(e.stdout or b'').decode(errors='replace') if isinstance(e.stdout,bytes) else (e.stdout or ''),'stderr':'TIMEOUT'}
    results.append(rec);checkpoint();print(label,rec['exit'],flush=True)
for name in ('DECOUPLING_E4_Progressive_v1','DECOUPLING_E4_Known11_Progressive_v1'):
    run(name+' staged test',E/name,['test_stages.py'])
for name in ('DECOUPLING_P4_1_Prospective_E3_v1','DECOUPLING_P42_E2_Frozen_11Checkpoint_v1','DECOUPLING_P43_E2_Bridge_v1','DECOUPLING_E4_Progressive_v1','DECOUPLING_E4_Known11_Progressive_v1'):
    run(name+' dense reference',H,['test_dense_reference.py',str(E/name)])
run('E5-A local tests',E/'DECOUPLING_E5A_Production_v1.0',['test_cpu.py','--local'])
for name in ('DECOUPLING_E5B_Full_Production_v1.0','DECOUPLING_E5B1_Fixed_Rays_v1.0','DECOUPLING_E5B_Production_v1.1'):
    run(name+' CPU tests',E/name,['test_cpu.py'])
run('E6 synthetic full workflow',E/'DECOUPLING_E5B_Full_Production_v1.0',['test_experiment_flow.py'])
if (E/'DECOUPLING_E5B_Production_v1.1/test_regression.py').exists():run('E6 pilot regression',E/'DECOUPLING_E5B_Production_v1.1',['test_regression.py'])
report=checkpoint()
print(json.dumps({k:v for k,v in report.items() if k!='tests'}));sys.exit(0 if report['all_pass'] else 1)
