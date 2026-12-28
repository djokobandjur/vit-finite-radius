import argparse, fcntl, os, sys, time, subprocess
from pathlib import Path
import production as P

def code():return {p.name:P.sha(p) for p in P.HERE.glob('*.py')}
def freeze(root,out,phase,m):
 r,h=P.rows(root,phase); obj=dict(phase=phase,manifest=h,candidate=P.sha(P.CAND),models={m:P.pins(root,m)},code=code())
 f=out/'frozen.json'
 if f.exists():assert P.read(f)==obj
 else:P.atomic(f,obj)
 return obj

def valid(out,m,i,metric,lock,require_pass=False):
 d=out/m/f'{i:04d}_{metric}'; f=d/'result.json'
 if not f.exists():return False
 a=P.read(f);assert a['model']==m and a['index']==i and a['metric']==metric and a['phase']==lock['phase'] and a['manifest']==lock['manifest'] and a['pins']==lock['models'][m]
 assert set(a['receipts'])=={'01_early.json','02_B.json','03_reference.json'}
 assert all(P.sha(d/k)==v for k,v in a['receipts'].items())
 assert a['status'] in ('PASS','REVIEW')
 if require_pass:assert a['status']=='PASS',str(f)
 return True

def block(root,out,phase,m,lo,hi,fd):
 subprocess.run([sys.executable,str(P.HERE/'production.py'),'block','--root',str(root),'--out',str(out),'--phase',phase,'--model',m,'--lo',str(lo),'--hi',str(hi)],check=True,pass_fds=(fd,))

def main():
 a=argparse.ArgumentParser();a.add_argument('action',choices=['admit','worker','status']);a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--slot',type=int);a=a.parse_args();root=a.root;out=a.out;out.mkdir(parents=True,exist_ok=True)
 assert P.sha(P.CAND)=='252d62b5c153ca2a604bd65a509d7a318619e181d25f7539dcfeb17e6a165ecd' and P.sha(P.MAN)=='1b4566b8ed3b712a7326b15f574d399b1f090dd8f0585daa08fc377e7954d3ae'
 if a.action=='admit':
  assert a.slot in (1,2,3,4,5,6);m=P.NEW[a.slot-1];d=out/m;d.mkdir(exist_ok=True)
  with (d/'admit.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   pilot=d/'pilot'; lock=freeze(root,pilot,'pilot',m)
   if a.slot in (1,3,4):
    old=root/'DECOUPLING_P6_E4_Production_New3_Pilot_v1_results'; oldlock=P.read(old/'frozen.json');assert oldlock['models'][m]==lock['models'][m] and oldlock['candidate']==lock['candidate'] and oldlock['manifest']==lock['manifest']
    for k in ('stages.py','trace_engine.py','numerics.py','policy.py','new_operator_source.py','naver_operator.py'):assert oldlock['code'][k]==lock['code'][k]
    assert all(valid(old,m,i,k,oldlock,True) for i in range(2) for k in ('raw','centered'))
   else:
    block(root,pilot,'pilot',m,0,2,f.fileno());assert all(valid(pilot,m,i,k,lock,True) for i in range(2) for k in ('raw','centered'))
   freeze(root,d/'E4','E4',m);print('ADMITTED',m,flush=True)
  return
 if a.action=='status':
  for m in P.NEW:
   d=out/m/'E4'; fs=list(d.glob(f'{m}/*/result.json')); from collections import Counter
   print(m,'ADMITTED' if (d/'frozen.json').exists() else 'PENDING',len(fs),'/2048',dict(Counter(P.read(f)['status'] for f in fs)))
  return
 # Only admitted New6; no access to E4 until its model has passed pilot.
 while True:
  worked=False; pending=False
  for lo in range(0,1024,32):
   for m in P.NEW:
    d=out/m/'E4';f=d/'frozen.json'
    if not f.exists():pending=True;continue
    lock=P.read(f);assert lock['code']==code(); hi=lo+32
    with (d/f'block_{lo:04d}.lock').open('a') as l:
     try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:pending=True;continue
     if all(valid(d,m,i,k,lock) for i in range(lo,hi) for k in ('raw','centered')):continue
     print('BLOCK',m,lo,hi,flush=True);block(root,d,'E4',m,lo,hi,l.fileno());worked=True
  if not pending and not worked:print('NEW6_COMPLETE',flush=True);return
  if not worked:time.sleep(30)
if __name__=='__main__':main()
