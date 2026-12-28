"""Shared Lustre model queue; no slot edits. One GPU worker per terminal."""
import argparse,fcntl,subprocess,sys,time,os,socket
from core import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','production'],required=True);a=p.parse_args()
    verify_inputs();os.umask(0o002)
    for d in ('locks','cases','logs','receipts'):(ROOT/d).mkdir(parents=True,exist_ok=True)
    assert os.access(ROOT,os.W_OK),'Shared results directory is not writable'
    indices=SPEC['pilot_indices'] if a.stage=='pilot' else range(len(ROWS))
    if a.stage=='production':
        for m in SPEC['models']:
            for i in SPEC['pilot_indices']:assert read_case(m,i)['status']=='PASS',('pilot incomplete/REVIEW',m,i)
    failed=[]
    for m in SPEC['models']:
        with (ROOT/'locks'/f'{m}.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            existing=[i for i in indices if path_for(m,i).exists()]
            if any(read_case(m,i)['status']!='PASS' for i in existing):print('REVIEW preserved',m,flush=True);failed.append(m);continue
            if len(existing)==len(indices):continue
            stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());log=ROOT/'logs'/f'{m}_{a.stage}_{stamp}_{socket.gethostname()}_{os.getpid()}.log'
            print('START',m,a.stage,log,flush=True)
            with log.open('a',buffering=1) as out:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(H/'run_model.py'),'--model',m,'--stage',a.stage],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,pass_fds=(lock.fileno(),))
                try:
                    for line in proc.stdout:out.write(line);print(line,end='',flush=True)
                    rc=proc.wait()
                except KeyboardInterrupt:
                    proc.terminate();proc.wait();raise
                out.write(f'WORKER_EXIT={rc}\n')
            if rc:failed.append(m)
    print('WORKER FINISHED; failures/review:',failed,flush=True)
    return bool(failed)
if __name__=='__main__':sys.exit(main())
