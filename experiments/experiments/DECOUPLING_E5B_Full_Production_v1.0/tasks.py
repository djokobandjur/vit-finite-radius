"""Checkpointed spectral, radius, PGD and calibration stages for E5-B.

Stage transitions are saved before proceeding. No E6 images can enter these functions.
"""
from __future__ import annotations
import math,time
import torch
from core import save_json
from runtime import ce,ggn,StreamCalibration

TOL=2e-5

def unit(v):
 n=v.norm();assert torch.isfinite(n) and n>0
 return v/n

def project(v,R):return v*torch.clamp(torch.as_tensor(R,device=v.device,dtype=v.dtype)/v.norm().clamp_min(1e-30),max=1.)

def initialize(op,seed):
 gen=torch.Generator(device=op.zero.device).manual_seed(seed)
 return dict(stage='spectral',power=dict(q=unit(torch.randn(op.d,dtype=op.zero.dtype,device=op.zero.device,generator=gen)),history=[]),calibration={},pgd=dict(),elapsed=0.,created=time.time())

def spectral(op,A,st,save,max_steps=128):
 a=st['power'];q=a['q'].to(op.zero.device)
 while len(a['history'])<max_steps:
  w=ggn(op,q,A);lam=float(q@w);assert lam>0
  residual=float((w-lam*q).norm())/lam
  drift=abs(lam-a['history'][-1]['ritz'])/lam if a['history'] else float('inf')
  a['history'].append(dict(iteration=len(a['history'])+1,ritz=lam,residual=residual,drift=drift))
  converged=len(a['history'])>=3 and all(z['residual']<=1e-3 and z['drift']<=1e-4 for z in a['history'][-3:])
  if converged:
   a['q']=q.detach().cpu();st['q']=q.detach().cpu()
   st['spectrum']=dict(ritz=lam,residual=residual,history=a['history'],converged=True)
   st['stage']='radius';save(st);return
  q=unit(w);a['q']=q.detach().cpu();save(st)
  print('GGN',len(a['history']),lam,residual,drift,flush=True)
 lam=a['history'][-1]['ritz'];residual=a['history'][-1]['residual']
 st['spectrum']=dict(ritz=lam,residual=residual,history=a['history'],converged=False)
 st['stage']='SPECTRAL_REVIEW';save(st)
 raise RuntimeError('GGN eigenvector not converged within 128 iterations; no silent use of approximate q')

def _scalar_root(cal,vec,metric,target,st,key,save,max_radius):
 """Dyadic bracket plus bisection, exactly one checkpoint per rho evaluation."""
 d=st['calibration'].setdefault(key,dict(phase='bracket',lo=0.,hi=None,trace=[]))
 if d.get('done'):return float(d['alpha'])
 if d['hi'] is None:d['hi']=max(float(vec.norm())/32,1e-8)
 for _ in range(90):
  if d['phase']=='bracket':
   alpha=float(d['hi']);rho=float(cal.rho(alpha*vec)[metric]);d['trace'].append(dict(alpha=alpha,rho=rho));save(st)
   if abs(rho-target)<=TOL:d.update(done=True,alpha=alpha,rho=rho);save(st);return alpha
   if rho<target:
    if alpha>=max_radius:break
    d['lo']=alpha;d['hi']=min(2*alpha,max_radius)
   else:d['phase']='bisection'
  else:
   alpha=(d['lo']+d['hi'])/2;rho=float(cal.rho(alpha*vec)[metric]);d['trace'].append(dict(alpha=alpha,rho=rho));save(st)
   if abs(rho-target)<=TOL:d.update(done=True,alpha=alpha,rho=rho);save(st);return alpha
   if rho<target:d['lo']=alpha
   else:d['hi']=alpha
  save(st)
 raise RuntimeError(f'Calibration could not bracket/solve {key} rho={target} within allowed radius')

def radius(op,A,C,st,save,factor=1.):
 q=unit(st['q'].to(op.zero.device));cal=StreamCalibration(op,C)
 a=[]
 for sign in (+1,-1):
  key='radius_'+('positive' if sign==1 else 'negative')
  a.append(_scalar_root(cal,sign*q,'layer',.03*factor,st,key,save,max_radius=op.norm*.5))
 R=min(a);pos,_=ce(op,R*q,A);neg,_=ce(op,-R*q,A)
 signed=q if pos>=neg else -q
 st.update(R=float(R),S1=(R*signed).cpu(),clean_A_CE=ce(op,op.zero,A)[0],stage='pgd',radius_by_sign=a,s1_orientation=1 if pos>=neg else -1)
 st['pgd']=dict(restart=0,step=0,step_fraction=.1,history=[],best_CE=float('-inf'),best_vector=None,best_per_start=[],last_completed=[],current=(R*signed).cpu())
 save(st)

def _seeded(op,idx,R,q,seed):
 if idx==0:return R*q.clone()
 if idx==1:return -R*q.clone()
 gen=torch.Generator(device=op.zero.device).manual_seed(seed+100003*idx)
 return R*unit(torch.randn(op.d,device=op.zero.device,dtype=op.zero.dtype,generator=gen))

def _initial_pgd(op,st,seed):
 a=st['pgd'];idx=a['restart'];q=unit(st['q'].to(op.zero.device))
 v=_seeded(op,idx,st['R'],q,seed)
 a.update(step=0,step_fraction=.1,current=v.detach().cpu(),restart_best=float('-inf'),restart_vector=v.detach().cpu(),trace=[],early_stop_reason=None)

def _pgd_one(op,A,v,step,R,prev_best):
 val,g=ce(op,v,A,True);norm=float(g.norm())
 if norm<1e-30:return v,val,step,False,'zero_gradient'
 direction=g/norm;d=step
 for i in range(12):
  trial=project(v+R*d*direction,R)
  vv,_=ce(op,trial,A)
  if vv>=val-1e-10 and vv-val>=1e-4*float(g@(trial-v))-1e-10:
   return trial,float(vv),min(.1,d*1.5),True,'accepted'
  d*=.5
 return v,float(val),d,False,'line_search_failure'

def _finish_start(a):
 a['best_per_start'].append(dict(restart=a['restart'],best_CE=a['restart_best'],steps=a['step'],trace=a['trace']))
 if a['restart_best']>a['best_CE']:
  a['best_CE']=a['restart_best'];a['best_vector']=a['restart_vector']
 a['restart']+=1

def optimize(op,A,st,save,seed,max_winner=200):
 a=st['pgd'];R=st['R']
 while True:
  r=int(a['restart'])
  if r<5:
   if a['step']==0 and not a.get('trace'):_initial_pgd(op,st,seed);save(st)
   horizon=100
  else:
   if r==5 and a['step']==0 and not a.get('trace'):
    a.update(current=a['best_vector'],restart_best=a['best_CE'],restart_vector=a['best_vector'],trace=[],step_fraction=.1,early_stop_reason=None);save(st)
   horizon=max_winner-100
  if r>5:break
  v=a['current'].to(op.zero.device);cur=float(a['step_fraction'])
  while a['step']<horizon and not a.get('early_stop_reason'):
   v,val,cur,ok,reason=_pgd_one(op,A,v,cur,R,a['best_CE'])
   a['step']+=1;a['current']=v.detach().cpu();a['step_fraction']=cur
   if val>a['restart_best']:
    a['restart_best']=float(val);a['restart_vector']=v.detach().cpu()
   a['trace'].append(dict(step=a['step'],CE=float(val),step_fraction=cur,accepted=ok))
   if r==5 and a['step']==100:
    a['best_200']=max(a['best_CE'],a['restart_best'])
   if not ok:a['early_stop_reason']=reason
   if a['step']%5==0 or not ok:save(st)
   if a['step']%10==0:print('PGD',r,a['step'],val,'best',a['restart_best'],flush=True)
   if not ok:
    a['early_stop_reason']=reason
    break
  # Baselines for the locked analysis after 100, 200, conditional 400.
  if r==5:
   a['best_200']=a.get('best_200',max(a['best_CE'],a['restart_best']))
   if max_winner==400:a['best_400']=max(a['best_CE'],a['restart_best'])
   a['Full']=(a['restart_vector'] if a['restart_best']>a['best_CE'] else a['best_vector'])
   a['final_trace']=a['trace'];a['restart']=6;save(st)
   break
  _finish_start(a)
  a.update(step=0,trace=[],step_fraction=.1,restart_best=float('-inf'),restart_vector=None,current=None,early_stop_reason=None)
  save(st)
 a['best_100']=max(x['best_CE'] for x in a['best_per_start'])
 a['second_100']=sorted((x['best_CE'] for x in a['best_per_start']),reverse=True)[1]
 st['Full']=a['Full'];st['stage']='calibration';save(st)

def calibrations(op,C,st,save,factor=1.):
 cal=StreamCalibration(op,C)
 for ray_name in ('S1','Full'):
  v=st[ray_name].to(op.zero.device)
  for metric,target in (('layer',.03*factor),('output',.05*factor)):
   key=f'{ray_name}_{metric}'
   _scalar_root(cal,v,metric,target,st,key,save,max_radius=max(64.,op.norm*.5))
 st['stage']='ready';save(st)


def continue400(op,A,st,save):
 """Continue the exact winner trajectory, including terminal line-search state."""
 a=st['pgd'];assert a.get('best_200') is not None
 if not a.get('extension_initialized'):
  a.update(restart=5,extension_initialized=True)
  for key in ('Full_layer','Full_output'):st['calibration'].pop(key,None)
  save(st)
 optimize(op,A,st,save,seed=0,max_winner=400)
