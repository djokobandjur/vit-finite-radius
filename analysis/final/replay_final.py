import argparse,csv,hashlib,json,math,os,pathlib,shutil,subprocess,sys
R=pathlib.Path(__file__).resolve().parent

def compare(x,y):
    if type(x)!=type(y): raise ValueError('type mismatch')
    if isinstance(x,dict):
        if x.keys()!=y.keys(): raise ValueError('keys mismatch')
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        if len(x)!=len(y): raise ValueError('length mismatch')
        for a,b in zip(x,y): compare(a,b)
    elif isinstance(x,float):
        if not math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12): raise ValueError((x,y))
    elif x!=y: raise ValueError((x,y))

def check(a,b):
    if not b.is_file() or not b.stat().st_size: raise RuntimeError('Missing or empty output: '+str(b))
    if a.suffix=='.json': compare(json.loads(a.read_text()),json.loads(b.read_text()))
    elif a.suffix=='.csv':
        def rows(p):
            def val(s):
                try: return float(s) if s else s
                except ValueError: return s
            with p.open(newline='',encoding='utf8') as f: return [[val(s) for s in r] for r in csv.reader(f)]
        compare(rows(a),rows(b))
    elif a.suffix=='.tex':
        if a.read_text(encoding='utf8')!=b.read_text(encoding='utf8'): raise ValueError(str(b))
    elif a.suffix=='.pdf':
        if not b.read_bytes().startswith(b'%PDF-') or b'%%EOF' not in b.read_bytes()[-1024:]: raise ValueError(str(b))
    else: raise ValueError(str(b))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=pathlib.Path,required=True); a=p.parse_args(); out=a.out.resolve(); repo=R.parents[1]
    if sys.flags.optimize or out==repo or repo in out.parents: p.error('External output and Python without -O required')
    for line in (R/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        if hashlib.sha256((R/n).read_bytes()).hexdigest()!=h: raise RuntimeError(n)
    steps=json.loads((R/'outputs.json').read_text()); out.mkdir(parents=True,exist_ok=False); work=out/'source_package'; report={'status':'RUNNING','checks':[],'new_gpu_execution':False,'figure_check':'fresh PDF only'}
    def save(): (out/'report.json').write_text(json.dumps(report,indent=2))
    try:
        shutil.copytree(R,work)
        for n in {n for v in steps.values() for n in v}: (work/n).unlink()
        env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg'); env.pop('PYTHONOPTIMIZE',None)
        for name,outputs in steps.items():
            with (out/(name+'.log')).open('w',encoding='utf8') as f: subprocess.run([sys.executable,'-B',name+'.py'],cwd=work/'analysis',env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            for n in outputs: check(R/n,work/n)
            report['checks'].append({'name':name,'status':'PASS','outputs':len(outputs)}); save(); print('PASS',name,flush=True)
        report['status']='PASS'
    except BaseException:
        report['status']='FAIL'; raise
    finally: save()
if __name__=='__main__': main()
