#!/usr/bin/env python3
"""CPU self-tests: provenance, selections, atomic restart, safe locks and analysis compatibility."""
import hashlib,importlib.util,json,os,pathlib,subprocess,sys,tempfile
from core import HERE,Checkpoints,sha,read,save_json,job_lock

def test_manifest():
 spec=read(HERE/'spec.json')
 assert sha(HERE/'analysis/e5b_analysis.py')==spec['analysis_sha256']
 assert sha(HERE/'source/A_C_samples.json')==spec['A_C_samples_sha256']
 assert sha(HERE/'source/E6_candidate_v1.json')==spec['E6_manifest_sha256']
 a=read(HERE/'source/A_C_samples.json');e=read(HERE/'source/E6_candidate_v1.json')
 assert [len(a['splits'][k]) for k in ('A','C')]==[1280,256]
 assert len(e)==1024 and len({r['sha256'] for r in e})==1024
 old={r['path'] for k in a['splits'] for r in a['splits'][k]}
 assert not old&{r['path'] for r in e}
 assert len(spec['main_models'])==12 and len(spec['pilot_models'])==2
 print('PASS source/manifest integrity, 12+2 models, E6 distinct from A/C/E')

def test_recovery():
 import torch
 with tempfile.TemporaryDirectory() as d:
  id={'model':'toy','version':1};c=Checkpoints(d,id)
  assert c.load() is None
  v=torch.arange(10,dtype=torch.float64)
  c.save(dict(stage='spectral',vector=v,step=1))
  c.save(dict(stage='pgd',vector=2*v,step=5))
  assert c.load()['step']==5
  # Corrupt the newest slot, then recover the older intact state.
  p=pathlib.Path(d)/'state1.pt';p.write_bytes(b'corrupt')
  assert c.load()['step']==1
  c.save(dict(stage='pgd',vector=3*v,step=10))
  assert c.load()['step']==10
  with job_lock(d) as yes:
   assert yes
   with job_lock(d) as no:assert not no
  with job_lock(d) as yes:assert yes
 print('PASS dual-slot SHA recovery, corrupted newest state, lock release')

def test_group_filter():
 import torch
 from torch import nn
 from runtime import build_space
 class Block(nn.Module):
  def __init__(self):
   super().__init__();self.attn=nn.Module();self.attn.qkv=nn.Linear(4,12,bias=False)
   self.mlp=nn.Module();self.mlp.fc1=nn.Linear(4,8,bias=False);self.mlp.fc2=nn.Linear(8,4,bias=False)
 class Toy(nn.Module):
  def __init__(self):
   super().__init__();self.blocks=nn.Sequential(Block(),Block());self.rel_pos=nn.Module();self.rel_pos.mlp=nn.Module();self.rel_pos.mlp.fc1=nn.Linear(4,5,bias=False)
  def forward(self,x):
   b=self.blocks[0];return b.attn.qkv(x).sum(-1,keepdim=True)
 m=Toy().double()
 q=build_space(m,'qkv',(2,96));assert q.d==96;q.close()
 ml=build_space(m,'mlp',(4,128));assert ml.d==128 and all('rel_pos' not in k for k in ml.keys);ml.close()
 print('PASS strict QKV/MLP key selection, rel_pos exclusion')

def test_optimizer_replay():
 import torch, tasks
 from tempfile import TemporaryDirectory
 saved=tasks.ce
 target=torch.tensor([.7,.3],dtype=torch.float64)
 def ce_mock(op,v,A,gradient=False):
  z=-float(((v-target)**2).sum())
  return z,(-2*(v-target) if gradient else None)
 tasks.ce=ce_mock
 try:
  def evolve(v,step,start,end):
   for j in range(start,end):
    v,loss,step,ok,why=tasks._pgd_one(None,None,v,step,1.,0.)
    assert ok
   return v,step
  start=torch.tensor([-.2,.4],dtype=torch.float64)
  plain,_=evolve(start,.1,0,15)
  with TemporaryDirectory() as folder:
   c=Checkpoints(folder,{'test':'PGD_interrupt'})
   mid,eta=evolve(start,.1,0,10)
   c.save(dict(v=mid,eta=eta,step=10))
   state=c.load();resumed,_=evolve(state['v'],state['eta'],state['step'],15)
   assert torch.equal(plain,resumed)
 finally:tasks.ce=saved
 print('PASS deterministic PGD checkpoint/restart versus uninterrupted 15 updates (CPU toy)')

def test_analysis():
 x=HERE/'analysis';p=x/'e5b_analysis.py'
 q=subprocess.run([sys.executable,str(p),'check',str(HERE/'source/primer_cases.csv'),str(HERE/'source/primer_rays.csv'),'--rehearsal'],capture_output=True,text=True)
 assert q.returncode==0,(q.stderr,q.stdout)
 print('PASS immutable analysis parser on example tables')

if __name__=='__main__':
 test_manifest();test_recovery();test_group_filter();test_optimizer_replay();test_analysis();print('E5B_PRODUCTION_CPU_TEST_PASS')
