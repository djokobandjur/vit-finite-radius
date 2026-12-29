import argparse, hashlib, json, math, os, pathlib, shutil, subprocess, sys, zipfile
R=pathlib.Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=pathlib.Path,required=True); p.add_argument('--manuscript-zip',type=pathlib.Path); a=p.parse_args()
    out=a.out.resolve(); repo=R.parents[1]
    if out==repo or repo in out.parents or sys.flags.optimize: p.error('Use an external output directory and Python without -O')
    for line in (R/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        if hashlib.sha256((R/n).read_bytes()).hexdigest()!=h: raise RuntimeError(n)
    out.mkdir(parents=True,exist_ok=False); work=out/'source_package'; shutil.copytree(R,work)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg'); env.pop('PYTHONOPTIMIZE',None)
    report={'status':'RUNNING','new_gpu_execution':False,'checks':[]}; rp=out/'report.json'
    def save(): rp.write_text(json.dumps(report,indent=2))
    def run(name):
        with (out/(name+'.log')).open('w',encoding='utf8') as f: r=subprocess.run([sys.executable,'-B',name+'.py'],cwd=work/'analysis',env=env,stdout=f,stderr=subprocess.STDOUT)
        report['checks'].append({'name':name,'returncode':r.returncode}); save()
        if r.returncode: raise RuntimeError(name)
        print('PASS',name,flush=True)
    try:
        if a.manuscript_zip:
            original=dict((n,h) for h,n in (l.split('  ',1) for l in (R/'ORIGINAL_SHA256SUMS').read_text().splitlines()))
            with zipfile.ZipFile(a.manuscript_zip) as z:
                for n in ('main.tex','supplement.tex'):
                    b=z.read('source_package/'+n)
                    if hashlib.sha256(b).hexdigest()!=original[n]: raise RuntimeError(n)
                    (work/n).write_bytes(b)
        for n in ('midray','later18','weights12','parts12','extra_rules','supp_tables','figures','supp_figures'): run(n)
        if a.manuscript_zip:
            run('check_numbers'); log=(out/'check_numbers.log').read_text(encoding='utf8')
            if '1145 of 1145 printed values and rows agree with the data' not in log or 'NOT FOUND' in log: raise RuntimeError('Printed values mismatch')
        else: report['checks'].append({'name':'check_numbers','status':'SKIPPED_PRIVATE_MANUSCRIPT_NOT_SUPPLIED'})
        def compare(x,y):
            if type(x)!=type(y): raise RuntimeError('JSON type mismatch')
            if isinstance(x,dict):
                if x.keys()!=y.keys(): raise RuntimeError('JSON keys mismatch')
                for k in x: compare(x[k],y[k])
            elif isinstance(x,list):
                if len(x)!=len(y): raise RuntimeError('JSON length mismatch')
                for u,v in zip(x,y): compare(u,v)
            elif isinstance(x,float):
                if not math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12): raise RuntimeError((x,y))
            elif x!=y: raise RuntimeError((x,y))
        for f in (R/'analysis').glob('*numbers.json'):
            compare(json.loads(f.read_text()),json.loads((work/'analysis'/f.name).read_text()))
        for f in (R/'analysis/tables').glob('*.tex'):
            if f.read_text()!= (work/'analysis/tables'/f.name).read_text(): raise RuntimeError(f.name)
        report['status']='PASS'
    except BaseException:
        report['status']='FAIL'; raise
    finally: save()
if __name__=='__main__': main()
