#!/usr/bin/env python3
"""Run jobs dynamically; replay exactly the same command on a replacement GPU session."""
import argparse,os,subprocess,sys,time
from pathlib import Path
from core import HERE,ROOT,OUT,job_lock,read

PILOT=['augreg_vit_base','swin_base']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['pilot','main'],default='pilot');ap.add_argument('--group',choices=['qkv','mlp'],default=None);ap.add_argument('--pilot-images',default=None);ap.add_argument('--factor',type=float,default=1.);ap.add_argument('--extend',action='store_true')
 a=ap.parse_args()
 if a.stage=='pilot':models=PILOT
 else:
  gates=OUT/'gates.json'
  assert gates.exists(),'No locked pilot gates.json; do not start main panel'
  decision=read(gates)
  main=read(HERE/'spec.json')['main_models']
  models=main
 groups=[a.group] if a.group else ['qkv','mlp']
 for model in models:
  for group in groups:
   if a.stage=='main' and read(OUT/'gates.json')[group]['DECISION']!='go':
    print('GATED_OUT',model,group,flush=True);continue
   factor=float(read(OUT/'gates.json')[group]['factor']) if a.stage=='main' else a.factor
   suffix='' if factor==1. else '_factor'+str(factor)
   if a.extend:suffix+='_steps400'
   d=OUT/a.stage/(model+'_'+group+suffix)
   with job_lock(d) as mine:
    if not mine:print('BUSY',model,group,flush=True);continue
    if (d/'result.json').exists():
     p=read(d/'result.json')
     if p['status'] in ('EVAL_PASS','AUDIT_EXCLUDED'):print('PRESERVED',model,group,p['status'],flush=True);continue
    cmd=[sys.executable,'-B','-u',str(HERE/'run.py'),'--stage',a.stage,'--model',model,'--group',group,'--factor',str(factor)]
    if a.extend:cmd.append('--extend')
    if a.pilot_images:cmd+=['--pilot-images',a.pilot_images]
    print('START',model,group,flush=True)
    code=subprocess.call(cmd,cwd=HERE)
    print('EXIT',model,group,code,flush=True)
 print('E5-B WORKER FINISHED',flush=True)

if __name__=='__main__':main()
