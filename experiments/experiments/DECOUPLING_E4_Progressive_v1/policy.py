"""Frozen feature contract. No training data or reference labels imported here."""
from math import log10,exp,isfinite
T=(0.,.125,.25,.5)
EPS=1e-15
def mag(a): return log10(max(abs(a),EPS))
def local(g,h,l):return l+g/2,l+h/2
def features(r,depth):
    p,h=local(r['G0'],r['H0'],r['L0'])
    f=[mag(p),mag(r['clean_ce']),mag(r['L0']),mag(r['G0']),mag(h-p)-mag(p),float(p*h<0)]
    for i in range(1,depth+1):
        u=r['L'+str(i)];v=r['G'+str(i)];w=r['H'+str(i)]
        f.extend([mag(u-r['L0'])-mag(p),float(u*p<0),mag(v-r['G0'])-mag(p),mag(w-v)-mag(p),float((w-v)*p<0)])
    if not all(map(isfinite,f)):raise ValueError('nonfinite feature')
    return f
def score(f,params):
    if len(f)!=len(params['w']):raise ValueError('feature count')
    z=params['a']+sum(w*(x-m)/sd for w,x,m,sd in zip(params['w'],f,params['mu'],params['sd']))
    return 1/(1+exp(-max(-500,min(500,z))))
def predict(row,params):
    out={}
    for name,m in params['p6'].items():
        p=score(features(row,m['depth']),m)
        out[name]={'risk':p,'retain':p<=m['cut']}
    return out
def screen(p,d,m):
    if not (isfinite(p) and isfinite(d)):raise ValueError('nonfinite B output')
    if abs(p)<=EPS or abs(d)<=EPS:return {'q':None,'flag':True}
    q=mag(p)-mag(d)
    return {'q':q,'flag':m['direction']*q>=m['cut']}

