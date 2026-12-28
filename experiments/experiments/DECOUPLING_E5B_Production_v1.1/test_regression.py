import tempfile, pathlib, math, json
from core import Checkpoints, save_json
from run import export_spectrum
from evaluation import audit_counts

def main():
 with tempfile.TemporaryDirectory() as d:
  c=Checkpoints(d,{'version':1});c.save({'x':1})
  before={p.name:p.read_bytes() for p in pathlib.Path(d).iterdir()}
  try:Checkpoints(d,{'version':2}).save({'x':2})
  except RuntimeError:pass
  else:raise AssertionError('overwrite allowed')
  assert before=={p.name:p.read_bytes() for p in pathlib.Path(d).iterdir()}
  print('PASS incompatible checkpoint protected')
  for cal in ('layer','output'):
   save_json(pathlib.Path(d)/f'0000_{cal}.json',{'rows':[{'audit':'PASS'},{'audit':'FAIL'}]})
  assert audit_counts(pathlib.Path(d),1)==(2,4)
  print('PASS audit counting')
 s={'history':[{'drift':math.inf},{'drift':0.01}]};o=export_spectrum(s)
 assert o['history'][0]['drift'] is None and s['history'][0]['drift']==math.inf
 json.dumps(o,allow_nan=False)
 for bad in (-math.inf,math.nan):
  try:json.dumps(export_spectrum({'history':[{'drift':bad}]}),allow_nan=False)
  except ValueError:pass
  else:raise AssertionError('unexpected nonfinite masked')
 print('PASS isolated positive infinity export')
if __name__=='__main__':main()
