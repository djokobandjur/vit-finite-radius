"""Scalar path derivatives, FP64 only; no integration and no optimization."""
import math
import torch
import torch.nn.functional as F
NODES=(0.,.25,.5,.75)

def scalar(v):
    x=float(v.detach()); assert math.isfinite(x); return x

def node(f,y,t,device):
    a=torch.tensor(t,device=device,dtype=torch.float64)
    with torch.no_grad():
        z,j=torch.func.jvp(f,(a,),(torch.ones_like(a),))
        assert z.shape==j.shape==(1,1000) and z.dtype==j.dtype==torch.float64
        p=z.softmax(-1); mean=(p*j).sum(-1,keepdim=True)
        L=scalar(mean.squeeze()-j[0,y.item()]); G=scalar((p*(j-mean).square()).sum())
        ce=scalar(F.cross_entropy(z,y))
    b=a.clone().requires_grad_(); zz=f(b); loss=F.cross_entropy(zz,y)
    rev=scalar(torch.autograd.grad(loss,b)[0]); primal_error=scalar((z-zz.detach()).abs().max())
    fd={}
    with torch.no_grad():
        for h in (1e-3,1e-4,1e-5):
            fd[str(h)]=scalar((F.cross_entropy(f(a+h),y)-F.cross_entropy(f(a-h),y))/(2*h))
    # Proposed numerical tolerances, not scientific acceptance thresholds.
    tol=1e-9+1e-6*abs(L); fd_tol=2e-8+2e-4*abs(L)
    ok=primal_error<=1e-9 and abs(rev-L)<=tol and min(abs(v-L) for v in fd.values())<=fd_tol
    return dict(t=t,CE=ce,L=L,G=G,reverse=rev,fd=fd,primal_error=primal_error,reverse_error=abs(rev-L),fd_best_error=min(abs(v-L) for v in fd.values()),pass_numerical=ok)

def evaluate(fs,y):
    rays=[]
    for f in fs:
        nodes=[node(f,y,t,y.device) for t in NODES]
        with torch.no_grad(): end=scalar(F.cross_entropy(f(torch.tensor(1.,dtype=torch.float64,device=y.device)),y))
        rays.append(dict(nodes=nodes,endpoint=end))
    def diff(i,k):return rays[1]['nodes'][i][k]-rays[0]['nodes'][i][k]
    l=[diff(i,'L') for i in range(4)]; p0=l[0]+.5*diff(0,'G'); d=(rays[1]['endpoint']-rays[0]['endpoint'])-diff(0,'CE')
    c=2/3*(l[1]-2*l[2]+l[3]) # E5 draft / open 3-point Newton-Cotes
    return dict(rays=rays,D=d,P0=p0,mid=l[2],correction=c,three=l[2]+c,accepted=abs(c)<abs(l[2]),tie=(d==0 or p0==0 or l[2]==0),local_error=p0*d<0,mid_error=l[2]*d<0,pass_numerical=all(q['pass_numerical'] for r in rays for q in r['nodes']))
