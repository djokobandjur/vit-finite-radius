"""Fixed-panel E5-A analysis. Only run for complete production; no fitting."""
import argparse, csv, math
from core import *

def main():
    import numpy as np
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    models=SPEC['models'];N=len(ROWS);K=len(models);shape=(K,N,2)
    vals={k:np.empty(shape,float) for k in ('D','P0','mid','m2','three','correction')};accept=np.zeros(shape,bool);audited=0
    rows=[]
    for j,m in enumerate(models):
        for i in range(N):
            r=read_case(m,i);assert r['status']=='PASS',('numerical review',m,i)
            for k,mode in enumerate(MODES):
                v=r['modes'][mode];pred=predictions(v['rays']);sc=score(v['rays'],pred)
                for key in vals:
                    assert math.isfinite(v[key]) and v[key]==sc[key],(m,i,mode,key)
                    vals[key][j,i,k]=v[key]
                assert v['accepted']==sc['accepted'];accept[j,i,k]=sc['accepted'];assert v['audit_performed']==audit_index(i)
                if audit_index(i):assert v['numerical_ok'] is True;audited+=1
                rows.append(dict(model=m,index=i,image_id=r['image']['image_id'],mode=mode,**{k:v[k] for k in vals},accepted=v['accepted'],truth_tie=sc['truth_tie'],local_error=sc['local_error'],mid_error=sc['mid_error'],m2_error=sc['m2_error'],three_error=sc['three_error']))
    valid=vals['D']!=0;errors={k:(np.sign(vals[k])!=np.sign(vals['D'])) & valid for k in ('P0','mid','m2','three')};kept=accept & valid
    def stats(mask):
        n=int((valid&mask).sum());a=int((kept&mask).sum());wrong=int((errors['mid']&kept&mask).sum())
        return dict(total=int(mask.sum()),truth_ties=int((mask&~valid).sum()),valid=n,accepted=a,coverage=a/n if n else None,accepted_mid_errors=wrong,accepted_mid_risk=wrong/a if a else None,**{k+'_errors':int((e&mask).sum()) for k,e in errors.items()},**{k+'_risk':int((e&mask).sum())/n if n else None for k,e in errors.items()},**{k+'_MAE':float(np.abs(vals[k]-vals['D'])[mask].mean()) for k in errors})
    by=[]
    for j,m in enumerate(models):
        mask=np.zeros(shape,bool);mask[j]=True;by.append(dict(model=m,**stats(mask)))
    total=stats(np.ones(shape,bool));wins=sum(r['mid_errors']<r['P0_errors'] for r in by);losses=sum(r['mid_errors']>r['P0_errors'] for r in by);n=wins+losses
    # Exact two-sided sign test, tied checkpoint differences dropped.
    pvalue=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n) if n else 1.
    # Shared image clusters: same draw across all checkpoints and both calibrations.
    # Fixed-panel inference, not model-population inference. No independent-contrast bootstrap.
    count=kept.sum(axis=(0,2));wrong=(kept&errors['mid']).sum(axis=(0,2));valid_n=valid.sum(axis=(0,2));rng=np.random.default_rng(20261225);risk=[];coverage=[];macro=[]
    counts=kept.sum(axis=2);wrongs=(kept&errors['mid']).sum(axis=2)
    for _ in range(100):
        w=rng.multinomial(N,np.full(N,1/N),size=100)
        den=w@count;num=w@wrong;assert (den>0).all();risk.extend(num/den);coverage.extend(den/(w@valid_n))
        md=w@counts.T;mn=w@wrongs.T
        if (md>0).all():macro.extend((mn/md).mean(axis=1))
    bound=float(np.quantile(risk,.95));total.update(upper95_image_bootstrap=bound,coverage_CI95=[float(x) for x in np.quantile(coverage,[.025,.975])],risk_CI95=[float(x) for x in np.quantile(risk,[.025,.975])],mean_model_accepted_risk=float(np.mean([r['accepted_mid_risk'] for r in by])) if all(r['accepted_mid_risk'] is not None for r in by) else None,mean_model_upper95=float(np.quantile(macro,.95)) if len(macro)==10000 else None,primary_sign_test=dict(wins=wins,losses=losses,ties=K-n,p_two_sided=pvalue,midpoint_improves=wins>losses and pvalue<.05),selfcheck_target=bound<.02 and total['coverage']>=2/3,audited_contrasts=audited)
    modes={m:stats(np.broadcast_to(np.arange(2)==k,shape)) for k,m in enumerate(MODES)}
    save(a.out/'summary.json',dict(pooled=total,by_model=by,by_mode=modes,notes='Fixed checkpoints; exact sign test nominal if checkpoints not independent. Truth ties excluded from ordering denominators; predictor ties counted wrong for nonzero D. All magnitudes retained. Bootstrap shared images, conditional on fixed panel; zero-error bootstrap not a distribution-free upper bound.'))
    with (a.out/'contrasts.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(total,indent=2))
if __name__=='__main__':main()
