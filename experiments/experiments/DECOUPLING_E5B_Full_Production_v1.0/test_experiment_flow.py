"""Synthetic FP64 integration test; no real model, image, or GPU evidence.
Uses the recovered runtime and stage functions with the unchanged numerical
thresholds and PGD horizons. Checks GGN against an independent dense Jacobian.
"""
import contextlib, io, json, math, tempfile
from pathlib import Path
import torch
from torch import nn
from runtime import build_space, ce, ggn, StreamCalibration
from tasks import initialize,spectral,radius,optimize,calibrations
from evaluation import measure
from core import Checkpoints

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Module(); self.block.attn=nn.Module()
        self.block.attn.qkv=nn.Linear(2,3,bias=False)
        self.block.mlp=nn.Module()
        self.block.mlp.fc1=nn.Linear(3,4,bias=False)
        self.block.mlp.fc2=nn.Linear(4,3,bias=False)
        self.head=nn.Linear(3,1000,bias=False)
    def forward(self,x):
        u=self.block.attn.qkv(x).tanh()
        return self.head(u+self.block.mlp.fc2(self.block.mlp.fc1(u).tanh()))
class Batches:
    def __init__(self,x,y):self.x=x;self.y=y;self.count=len(y)
    def __iter__(self):yield self.x,self.y

def run():
    torch.set_num_threads(1);torch.manual_seed(331)
    m=Tiny().double().eval().requires_grad_(False)
    A=Batches(torch.tensor([[.5,.1],[.6,.12]],dtype=torch.float64),torch.tensor([3,7]))
    C=Batches(torch.tensor([[.4,.08],[.55,.11]],dtype=torch.float64),torch.tensor([5,8]))
    x=torch.tensor([[.32,.23]],dtype=torch.float64);y=torch.tensor([9])
    results={}
    for group,expected in [('qkv',(1,6)),('mlp',(2,24))]:
        op=build_space(m,group,expected)
        assert torch.equal(op.f(op.zero,A.x),m(A.x))
        q=torch.ones_like(op.zero);q=q/q.norm()
        # Explicit per-image Jacobian and softmax covariance multiplication.
        dense=torch.zeros((op.d,op.d),dtype=torch.float64)
        for xx in A.x:
            f=lambda v:op.f(v,xx.unsqueeze(0))[0]
            J=torch.func.jacrev(f)(op.zero);p=f(op.zero).softmax(-1)
            dense+=J.T@(p[:,None]*J)-torch.outer(J.T@p,J.T@p)
        dense/=A.count
        e=float((ggn(op,q,A)-dense@q).abs().max());assert e<1e-12
        with tempfile.TemporaryDirectory() as td:
            store=Checkpoints(td,{'synthetic':True,'group':group})
            st=initialize(op,331)
            # Use real checkpoint machinery at stage boundaries. During iterative
            # updates use the same callbacks with an in-memory snapshot count.
            saved=0
            def save(s):
                nonlocal saved
                saved+=1
            with contextlib.redirect_stdout(io.StringIO()):
                spectral(op,A,st,save)
                assert st['stage']=='radius'
                store.save(st);st=store.load()
                radius(op,A,C,st,save,factor=.25)
                assert st['stage']=='pgd'
                store.save(st);st=store.load()
                optimize(op,A,st,save,seed=331,max_winner=200)
                assert st['stage']=='calibration'
                store.save(st);st=store.load()
                calibrations(op,C,st,save,factor=.25)
                assert st['stage']=='ready'
            assert abs(st['spectrum']['ritz']-float(torch.linalg.eigvalsh(dense)[-1]))<=1e-6
            assert len(st['pgd']['best_per_start'])==5
            assert float(st['Full'].norm())<=st['R']+1e-12
            assert ce(op,st['Full'],A)[0]>=ce(op,st['S1'],A)[0]-1e-10
            maxerr=0.;audits=0;cal=StreamCalibration(op,C)
            for ray in ('S1','Full'):
                for metric,target in [('layer',.0075),('output',.0125)]:
                    v=st[ray]*st['calibration'][ray+'_'+metric]['alpha']
                    err=abs(cal.rho(v)[metric]-target);assert err<=2e-5;maxerr=max(maxerr,err)
                    rec=measure(op,v,x,y,audit=True);assert rec['audit']=='PASS';audits+=1
            results[group]={'ggn_dense_max_abs_error':e,'spectrum_residual':st['spectrum']['residual'],'spectral_iterations':len(st['spectrum']['history']),'restarts':5,'pgd_updates':sum(a['steps'] for a in st['pgd']['best_per_start'])+len(st['pgd']['final_trace']),'calibration_max_abs_error':maxerr,'ray_audits_pass':audits,'stage_boundary_checkpoints':3,'save_callbacks':saved}
        op.close()
    print(json.dumps(results,indent=2))
if __name__=='__main__':run()
