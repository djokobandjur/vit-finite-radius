#!/usr/bin/env python3
"""Deterministic export to the immutable locked analysis input schema."""
import argparse,csv,gzip,json,os,sys
from pathlib import Path
from core import HERE,OUT,sha,read,save_json
sys.path.insert(0,str(HERE/'analysis'))
import e5b_analysis as A

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','main'],required=True);p.add_argument('--out',default=None);p.add_argument('--qkv-factor',type=float,default=1.);p.add_argument('--mlp-factor',type=float,default=1.);p.add_argument('--qkv-steps',type=int,choices=[200,400],default=200);p.add_argument('--mlp-steps',type=int,choices=[200,400],default=200);a=p.parse_args()
 spec=read(HERE/'spec.json');models=spec['pilot_models' if a.stage=='pilot' else 'main_models'];n=256 if a.stage=='pilot' else 1024
 root=OUT/a.stage;target=Path(a.out) if a.out else OUT/(a.stage+'_export');target.mkdir(parents=True,exist_ok=True)
 table=[];cases=[]
 for m in models:
  for g in ('qkv','mlp'):
   factor=(a.qkv_factor if g=='qkv' else a.mlp_factor)
   if a.stage=='main':
    gate=read(OUT/'gates.json')[g]
    if gate['DECISION']!='go':continue
    factor=float(gate['factor'])
   suffix='' if factor==1. else '_factor'+str(factor)
   if a.stage=='pilot' and (a.qkv_steps if g=='qkv' else a.mlp_steps)==400:suffix+='_steps400'
   d=root/(m+'_'+g+suffix);status=d/'result.json'
   if not status.is_file():
    if a.stage=='main':raise RuntimeError(f'Main job missing: {m}/{g}')
    raise RuntimeError(f'Pilot incomplete: {m}/{g}')
   r=read(status)
   if r['status']=='AUDIT_EXCLUDED' and a.stage=='main':print('AUDIT_EXCLUDED',m,g);continue
   assert r['status']=='EVAL_PASS',status
   ray=read(d/'rays.json')
   for key in ('S1','Full'):assert sha(d/(key+'.pt'))==ray['sha256'][key]
   st=ray['calibration'];table.append(dict(model=m,group=g,factor=ray['factor'],layers=ray['layers'],dimension=ray['dimension'],weights_sha256=ray['checkpoint'],S1_sha256=ray['sha256']['S1'],Full_sha256=ray['sha256']['Full'],clean_dev_ce=ray['clean_dev_ce'],R=ray['R'],best_100=ray['best_100'],best_200=ray['best_200'],best_400=ray['best_400'] if ray['best_400'] is not None else '',second_100=ray['second_100'],**{'dev_'+k:ray['A_CE'][k] for k in ('S1_layer','Full_layer','S1_output','Full_output')},**{'rho_'+k:st[k]['rho'] for k in ('S1_layer','Full_layer','S1_output','Full_output')},seconds=ray['seconds']))
   for i in range(n):
    for metric in ('layer','output'):
     pth=d/r.get('cases_dir','cases')/f'{i:04d}_{metric}.json';assert pth.is_file(),('Missing per-image case',pth)
     c=read(pth);assert c['identity']==r['identity']
     cases.extend(c['rows'])
 for row in cases:
  assert set(row)==set(A.KEYS+['CE'+j for j in ('0','125','25','50','75','875','1')]+['L'+j for j in ('0','125','25','50','75','875')]+['G'+j for j in ('0','125','25','50','75','875')]+['audit']), set(row)
 assert len(cases)==n*4*len(table)
 with (target/'rays.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=A.RAY_COLUMNS);w.writeheader();w.writerows(table)
 fields=A.KEYS+[f'CE{x}' for x in ('0','125','25','50','75','875','1')]+[f'L{x}' for x in ('0','125','25','50','75','875')]+[f'G{x}' for x in ('0','125','25','50','75','875')]+['audit']
 with gzip.open(target/'cases.csv.gz','wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(cases)
 save_json(target/'export.json',dict(stage=a.stage,models=sorted(set(x['model'] for x in table)),groups=sorted(set(x['group'] for x in table)),rows=len(cases),sha256_cases=sha(target/'cases.csv.gz'),sha256_rays=sha(target/'rays.csv')))
 print('EXPORTED',target,len(cases),'rays',len(table),flush=True)
 print('VALIDATE without viewing scientific outcome: python -B analysis/e5b_analysis.py check',target/'cases.csv.gz',target/'rays.csv')
if __name__=='__main__':main()
