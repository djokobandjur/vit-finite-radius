"""E5-B v1.0: atomic, content-addressed, dual-slot restart checkpoints.

On Lustre: use advisory flock per job. A crashed writer releases the OS lock;
the intact previous slot survives an interrupted write. Do not remove locks.
"""
from __future__ import annotations
import contextlib,fcntl,hashlib,json,os,shutil,tempfile,time,uuid
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/lustre/data/djoko.bandjur.ftnkm/Notebooks/DECOUPLING/DECOUPLING_Phase0/phase0_spectral_v1/ggn_hessian_seed42_v1/optimization_reliability_v1')
OUT=ROOT/'DECOUPLING_E5B_Full_Production_v1.0_results'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())

def atomic_bytes(p,data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
  os.chmod(tmp,0o664);os.replace(tmp,p)
  fd=os.open(str(p.parent),os.O_RDONLY)
  try:os.fsync(fd)
  finally:os.close(fd)
 finally:tmp.unlink(missing_ok=True)

def save_json(p,data):atomic_bytes(p,(json.dumps(data,indent=2,allow_nan=False,sort_keys=True)+'\n').encode())

class Checkpoints:
 """Keep two independent, checksummed states, never overwrite both in a step."""
 def __init__(self,folder,identity):
  self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
  self.identity=identity
 def load(self):
  import torch
  states=[]
  for slot in (0,1):
   p=self.folder/f'state{slot}.pt';m=self.folder/f'state{slot}.json'
   try:
    if not p.exists() or not m.exists():continue
    metadata=read(m)
    if metadata['sha256']!=sha(p) or metadata['identity']!=self.identity:continue
    x=torch.load(p,map_location='cpu',weights_only=True)
    if x['identity']!=self.identity or x['generation']!=metadata['generation']:continue
    states.append(x)
   except Exception:continue
  if not states:
   if any((self.folder/f"state{i}.{ext}").exists() for i in (0,1) for ext in ("pt","json")):
    raise RuntimeError("Existing checkpoints are incompatible or corrupt; refusing overwrite")
   return None
  return max(states,key=lambda x:x['generation'])
 def save(self,data):
  import torch
  current=self.load();gen=0 if current is None else current['generation']+1
  d=dict(data,identity=self.identity,generation=gen)
  slot=gen%2;p=self.folder/f'state{slot}.pt';tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
  try:
   with tmp.open('xb') as f:torch.save(d,f);f.flush();os.fsync(f.fileno())
   os.chmod(tmp,0o664);digest=sha(tmp);os.replace(tmp,p)
   save_json(self.folder/f'state{slot}.json',dict(sha256=digest,identity=self.identity,generation=gen,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  finally:tmp.unlink(missing_ok=True)
  return gen

@contextlib.contextmanager
def job_lock(folder):
 d=Path(folder);d.mkdir(parents=True,exist_ok=True)
 with (d/'worker.lock').open('a+') as f:
  try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:yield False;return
  try:yield True
  finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def files_digest(paths):
 h=hashlib.sha256()
 for p in paths:
  p=Path(p);h.update(p.name.encode()+b'\0'+sha(p).encode()+b'\0')
 return h.hexdigest()
