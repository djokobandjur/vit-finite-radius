from core import *
import subprocess,sys
stage=sys.argv[1];assert stage in ('pilot','benchmark','main')
failed=[]
for m in read(HERE/'spec.json')['main_models']:
 for g in ('qkv','mlp'):
  name=f'{m}_{g}';folder=HERE/'results'/stage/name
  with job_lock(HERE/'dispatch_locks'/stage/name) as mine:
   if not mine or (folder/'done.json').exists():continue
   r=subprocess.run([sys.executable,'-B','-u',str(HERE/'worker.py'),stage,'--job',name])
   if r.returncode:failed.append(name)
print('FAILED',failed,flush=True)
sys.exit(bool(failed))
