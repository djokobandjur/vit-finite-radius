import argparse,time
from datetime import datetime
from core import *
p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','production'],default='pilot');p.add_argument('--once',action='store_true');a=p.parse_args()
indices=SPEC['pilot_indices'] if a.stage=='pilot' else range(len(ROWS));n=len(indices);wanted=set(indices);cache={}
try:
 while True:
    rows=[];tot=rev=0
    for m in SPEC['models']:
        done=bad=0
        for file in (ROOT/'cases'/m).glob('[0-9][0-9][0-9][0-9].json'):
            i=int(file.stem)
            if i not in wanted:continue
            done+=1
            try:
                stamp=file.stat().st_mtime_ns
                if (m,i) not in cache or cache[m,i][0]!=stamp:
                    cache[m,i]=(stamp,read_case(m,i)['status']!='PASS')
                bad+=cache[m,i][1]
            except Exception:bad+=1
        logs=sorted((ROOT/'logs').glob(f'{m}_{a.stage}_*.log'),key=lambda x:x.stat().st_mtime)
        age='-';status='PENDING'
        if logs:
            q=logs[-1];age=f'{time.time()-q.stat().st_mtime:.0f}s'
            with q.open('rb') as f:f.seek(max(0,q.stat().st_size-4096));tail=f.read().decode(errors='replace')
            status='LOG ACTIVE' if 'WORKER_EXIT=' not in tail else ('STOPPED' if 'WORKER_EXIT=0' not in tail else 'INCOMPLETE')
        if done==n:status='PASS' if not bad else 'REVIEW'
        elif bad:status='REVIEW'
        tot+=done;rev+=bad;rows.append((m,done,bad,status,age))
    print('\033[2J\033[H',end='');print('E5-A',a.stage,datetime.now().isoformat(timespec='seconds'));print(f'IMAGES {tot}/{18*n} | CONTRASTS {2*tot}/{36*n} | REVIEW IMAGE PAIRS {rev} | {100*tot/(18*n):.2f}%');print('='*84)
    print(f'{"MODEL":36s}{"DONE":>10s}{"REVIEW":>9s}{"STATUS":>16s}{"LOG AGE":>12s}')
    for m,d,b,s,age in rows:print(f'{m:36s}{d:>5d}/{n:<4d}{b:>9d}{s:>16s}{age:>12s}')
    print('='*84);print('Refresh 15s | Ctrl+C exit | LOG ACTIVE = log evidence, not process proof',flush=True)
    if a.once:break
    time.sleep(15)
except KeyboardInterrupt:pass
