import math,json,sys
from core import *
# Exact rational proof: moments of open three-point rule through degree 3.
from fractions import Fraction as F
nodes=[F(1,4),F(1,2),F(3,4)];w=[F(2,3),-F(1,3),F(2,3)]
for k in range(4):assert sum(a*t**k for a,t in zip(w,nodes))==F(1,k+1)
assert (F(1,5)-sum(a*t**4 for a,t in zip(w,nodes)))/24==F(7,23040)
for k in range(4):
    rays=[dict(nodes=[dict(L=0.,G=0.,CE=0.) for t in NODES],endpoint=0.),dict(nodes=[dict(L=t**k,G=0.,CE=t**(k+1)/(k+1)) for t in NODES],endpoint=1/(k+1))]
    p=predictions(rays);s=score(rays,p);assert abs(p['three']-s['D'])<1e-15
assert len(ROWS)==len({x['image_id'] for x in ROWS})==len({x['sha256'] for x in ROWS})==1024
assert sha(H/'E5_candidate_v1.json')==SPEC['candidate_sha256'];assert len(SPEC['models'])==18
assert sum(audit_index(i) for i in range(1024))==19
if '--local' not in sys.argv:verify_inputs()
print('PASS: polynomial moments, error constant, scoring, manifest, audit schedule, source pins (unless --local)')
